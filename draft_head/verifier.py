"""Real online speculative decoder for Cohere Transcribe 2.0 with KV rollback & draft realignment.

Guarantees exact greedy parity against D0:
  - Proposes up to W tokens from the CTC draft head's collapsed token sequence.
  - Verifies all W tokens + predicts 1 bonus token in a single decoder forward pass.
  - Stops at the first mismatch, commits the target correction, and rolls back stale KV entries
    in-place via `cache.crop(-(k - accepted))` (preserving cross-attention KV cache).
  - Realigns the draft pointer onto the target stream after mismatches/insertions/deletions so
    subsequent draft tokens remain reusable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
import torch

from draft_head.heads import CTCDraftHead

_PUNCT_RE = re.compile(r"^[\s.,!?;:\-\"'()\[\]…]+$")


@dataclass
class VerifyStats:
    output_tokens_incl_eos: int
    draft_len: int
    passes: int
    total_proposed: int
    total_accepted: int
    rejections: int
    formatting_rejections: int
    rollbacks: int
    accepted_per_pass: list[int] = field(default_factory=list)
    draft_ms: float = 0.0
    verify_ms: float = 0.0
    encode_ms: float = 0.0

    @property
    def tokens_per_pass(self) -> float:
        return self.output_tokens_incl_eos / max(1, self.passes)

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted / max(1, self.total_proposed)

    @property
    def mean_accepted_prefix(self) -> float:
        return sum(self.accepted_per_pass) / max(1, len(self.accepted_per_pass))


def _is_formatting_mismatch(tokenizer, tok_a: int, tok_b: int) -> bool:
    """True if two differing tokens only differ by punctuation, whitespace, or casing."""
    if tokenizer is None:
        return False
    sa = tokenizer.decode([tok_a], skip_special_tokens=False)
    sb = tokenizer.decode([tok_b], skip_special_tokens=False)
    if _PUNCT_RE.match(sa) or _PUNCT_RE.match(sb):
        return True
    na = re.sub(r"[\s.,!?;:\-\"'()\[\]…]+", "", sa).lower()
    nb = re.sub(r"[\s.,!?;:\-\"'()\[\]…]+", "", sb).lower()
    return na == nb


def _is_punct_token(tokenizer, tok: int) -> bool:
    if tokenizer is None:
        return False
    s = tokenizer.decode([tok], skip_special_tokens=False)
    return bool(s) and bool(_PUNCT_RE.match(s))


class DraftAligner:
    """Bidirectional anchor aligner keeping a one-shot CTC draft synced with the verified target stream."""

    def __init__(self, draft: list[int], tokenizer=None, lookahead: int = 6):
        self.draft = draft
        self.n = len(draft)
        self.pos = 0
        self.tokenizer = tokenizer
        self.lookahead = lookahead
        self.consecutive_misses = 0

    def next_window(self, w: int) -> list[int]:
        if self.pos >= self.n or w <= 0:
            return []
        return self.draft[self.pos : min(self.n, self.pos + w)]

    def _find_bigram(self, t_prev: int, t_curr: int, lo: int, hi: int, anchor: int) -> int | None:
        lo = max(0, lo)
        hi = min(self.n - 1, hi)
        best: int | None = None
        best_dist = 10**9
        for j in range(lo, hi):
            if self.draft[j] == t_prev and self.draft[j + 1] == t_curr:
                dist = abs((j + 2) - anchor)
                if dist < best_dist:
                    best_dist = dist
                    best = j
        return best

    def advance_after_pass(
        self,
        k_proposed: int,
        accepted: int,
        emitted_last: int,
        recent_targets: list[int],
    ) -> None:
        """Update draft pointer after accepting `accepted` of `k_proposed` tokens and committing `emitted_last`."""
        self.pos += accepted

        if accepted == k_proposed:
            # All proposed drafts matched; emitted_last is the bonus token.
            self.consecutive_misses = 0
            if self.pos < self.n:
                if self.draft[self.pos] == emitted_last:
                    self.pos += 1
                    return
                # Check if bonus token appears shortly ahead (CTC insertion)
                end = min(self.n, self.pos + 1 + self.lookahead)
                for j in range(self.pos + 1, end):
                    if self.draft[j] == emitted_last:
                        self.pos = j + 1
                        return
                # If bonus is pure punctuation (CTC deletion), keep pos so draft[pos] is proposed next
                if _is_punct_token(self.tokenizer, emitted_last):
                    return
                # Otherwise assume 1-for-1 substitution at draft[pos]
                self.pos += 1
            return

        # Mismatch occurred at draft[self.pos]; target emitted correction `emitted_last`.
        if accepted == 0:
            self.consecutive_misses += 1
        else:
            self.consecutive_misses = 0

        # 1. Bidirectional 2-gram anchor search: recovers immediately from deletions, insertions, or overshoots.
        if len(recent_targets) >= 2:
            t_prev, t_curr = recent_targets[-2], recent_targets[-1]
            back = 6 if self.consecutive_misses < 2 else 16
            fwd = 16 if self.consecutive_misses < 2 else 32
            hit = self._find_bigram(t_prev, t_curr, self.pos - back, self.pos + fwd, self.pos)
            if hit is not None:
                self.pos = hit + 2
                self.consecutive_misses = 0
                return

        if self.pos >= self.n:
            return

        # 2. Local forward 1-gram search (handles CTC insertions / subword splits)
        search_fwd = self.lookahead if self.consecutive_misses < 2 else self.lookahead * 2
        end = min(self.n, self.pos + 1 + search_fwd)
        for j in range(self.pos + 1, end):
            if self.draft[j] == emitted_last:
                self.pos = j + 1
                return

        # 3. Local backward 1-gram search (recovers from 1-4 token cursor overshoot after a CTC deletion)
        if self.consecutive_misses >= 1:
            back_lo = max(0, self.pos - 4)
            for j in range(self.pos - 1, back_lo - 1, -1):
                if self.draft[j] == emitted_last:
                    self.pos = j + 1
                    return

        # 4. If target emitted pure punctuation that CTC omitted, don't advance past draft[pos].
        if _is_punct_token(self.tokenizer, emitted_last) and not _is_punct_token(self.tokenizer, self.draft[self.pos]):
            return

        # 5. Default: 1-for-1 substitution -> skip mismatched draft[pos].
        self.pos += 1


@torch.inference_mode()
def greedy_d0_decode(
    model,
    enc,
    attention_mask: torch.Tensor,
    prompt: torch.Tensor,
    stop_ids: set[int],
    max_new_tokens: int = 448,
) -> torch.Tensor:
    """Single-clip (or replicated batch) exact D0 greedy decode (stops at EOS of row 0)."""
    cache = None
    ids = prompt
    trace: list[torch.Tensor] = []
    for _ in range(max_new_tokens):
        y = model(
            encoder_outputs=enc,
            attention_mask=attention_mask,
            decoder_input_ids=ids,
            cache=cache,
            use_cache=True,
            return_dict=True,
        )
        cache = y.cache
        ids = y.logits[:, -1:].argmax(dim=-1)
        trace.append(ids)
        if ids[0, 0].item() in stop_ids:
            break
    else:
        raise RuntimeError(f"D0 did not hit EOS within {max_new_tokens} tokens")
    return torch.cat(trace, dim=1)


@torch.inference_mode()
def speculative_decode_b1(
    model,
    head: CTCDraftHead,
    enc,
    attention_mask: torch.Tensor,
    prompt: torch.Tensor,
    stop_ids: set[int],
    window: int = 8,
    max_new_tokens: int = 448,
    tokenizer=None,
    collect_stats: bool = True,
    sync_timers: bool = False,
) -> tuple[torch.Tensor, VerifyStats | None]:
    """Real online speculative decoding for batch size 1 with KV cache rollback and realignment.

    Returns (generated_ids [1, N_incl_eos], VerifyStats or None).
    """
    assert prompt.shape[0] == 1, "speculative_decode_b1 expects batch size 1"
    device = prompt.device

    if sync_timers:
        torch.cuda.synchronize()
    t_draft0 = time.perf_counter()
    packed, lengths = head.draft_greedy(enc.last_hidden_state, frame_mask=enc.attention_mask)
    draft_len = int(lengths[0].item())
    draft_list = packed[0, :draft_len].tolist()
    if sync_timers:
        torch.cuda.synchronize()
    draft_ms = (time.perf_counter() - t_draft0) * 1e3

    aligner = DraftAligner(draft_list, tokenizer=tokenizer)
    cache = None
    pending = prompt  # (1, P) on pass 0, then (1, 1)
    committed: list[int] = []
    accepted_per_pass: list[int] = []
    passes = 0
    total_proposed = 0
    total_accepted = 0
    rejections = 0
    formatting_rejections = 0
    rollbacks = 0

    if sync_timers:
        torch.cuda.synchronize()
    t_ver0 = time.perf_counter()

    while len(committed) < max_new_tokens:
        prop = aligner.next_window(window)
        k = len(prop)
        if k > 0:
            prop_t = torch.tensor([prop], dtype=torch.long, device=device)
            ids = torch.cat((pending, prop_t), dim=1)
        else:
            ids = pending

        y = model(
            encoder_outputs=enc,
            attention_mask=attention_mask,
            decoder_input_ids=ids,
            cache=cache,
            use_cache=True,
            return_dict=True,
        )
        cache = y.cache
        passes += 1

        # pred has k + 1 tokens: pred[0..k-1] verify prop[0..k-1], pred[k] is bonus
        pred = y.logits[0, -(k + 1) :].argmax(dim=-1).tolist()

        # Find first mismatch between prop and pred[:k]
        accepted = 0
        for j in range(k):
            if pred[j] == prop[j]:
                accepted += 1
            else:
                break

        # Commit pred[0..accepted] stopping immediately if EOS appears
        hit_eos = False
        emitted_tokens = pred[: accepted + 1]
        for idx, tok in enumerate(emitted_tokens):
            committed.append(tok)
            if tok in stop_ids:
                hit_eos = True
                # Adjust accepted count if EOS ended early
                accepted = min(accepted, idx)
                break

        if collect_stats:
            total_proposed += k
            total_accepted += accepted
            accepted_per_pass.append(accepted)
            if not hit_eos and accepted < k:
                rejections += 1
                if _is_formatting_mismatch(tokenizer, prop[accepted], pred[accepted]):
                    formatting_rejections += 1

        if hit_eos:
            break

        # Roll back stale KV cache entries for rejected proposals (k - accepted tokens)
        stale = k - accepted
        if stale > 0:
            cache.crop(-stale)
            rollbacks += 1

        last_tok = pred[accepted]
        pending = torch.tensor([[last_tok]], dtype=torch.long, device=device)
        aligner.advance_after_pass(k, accepted, last_tok, committed)

    if sync_timers:
        torch.cuda.synchronize()
    verify_ms = (time.perf_counter() - t_ver0) * 1e3

    out = torch.tensor([committed], dtype=torch.long, device=device)
    stats = (
        VerifyStats(
            output_tokens_incl_eos=len(committed),
            draft_len=draft_len,
            passes=passes,
            total_proposed=total_proposed,
            total_accepted=total_accepted,
            rejections=rejections,
            formatting_rejections=formatting_rejections,
            rollbacks=rollbacks,
            accepted_per_pass=accepted_per_pass,
            draft_ms=draft_ms,
            verify_ms=verify_ms,
        )
        if collect_stats
        else None
    )
    return out, stats


@torch.inference_mode()
def speculative_decode_replicated_batch(
    model,
    head: CTCDraftHead,
    enc,
    attention_mask: torch.Tensor,
    prompt: torch.Tensor,
    stop_ids: set[int],
    window: int = 8,
    max_new_tokens: int = 448,
    tokenizer=None,
) -> tuple[torch.Tensor, VerifyStats]:
    """Fixed active-batch speculative decode (replicated identical clip, matching oracle.py batch setup).

    Runs the real head + real batched verifier + real cache.crop rollback across all B rows,
    allowing direct apples-to-apples comparison against Experiment D's batched D0 and oracle.
    """
    b = prompt.shape[0]
    device = prompt.device

    packed, lengths = head.draft_greedy(enc.last_hidden_state, frame_mask=enc.attention_mask)
    draft_len = int(lengths[0].item())
    draft_list = packed[0, :draft_len].tolist()

    aligner = DraftAligner(draft_list, tokenizer=tokenizer)
    cache = None
    pending = prompt
    committed_chunks: list[torch.Tensor] = []
    committed_row0: list[int] = []
    accepted_per_pass: list[int] = []
    passes = 0
    total_proposed = 0
    total_accepted = 0
    rejections = 0
    formatting_rejections = 0
    rollbacks = 0

    while len(committed_row0) < max_new_tokens:
        prop = aligner.next_window(window)
        k = len(prop)
        if k > 0:
            prop_t = torch.tensor(prop, dtype=torch.long, device=device).unsqueeze(0).expand(b, k)
            ids = torch.cat((pending, prop_t), dim=1)
        else:
            ids = pending

        y = model(
            encoder_outputs=enc,
            attention_mask=attention_mask,
            decoder_input_ids=ids,
            cache=cache,
            use_cache=True,
            return_dict=True,
        )
        cache = y.cache
        passes += 1

        pred_all = y.logits[:, -(k + 1) :].argmax(dim=-1)  # (B, k+1)
        pred0 = pred_all[0].tolist()

        accepted = 0
        for j in range(k):
            if pred0[j] == prop[j]:
                accepted += 1
            else:
                break

        hit_eos = False
        emit_count = accepted + 1
        for idx in range(emit_count):
            tok = pred0[idx]
            committed_row0.append(tok)
            if tok in stop_ids:
                hit_eos = True
                emit_count = idx + 1
                accepted = min(accepted, idx)
                break

        committed_chunks.append(pred_all[:, :emit_count])
        total_proposed += k
        total_accepted += accepted
        accepted_per_pass.append(accepted)
        if not hit_eos and accepted < k:
            rejections += 1
            if _is_formatting_mismatch(tokenizer, prop[accepted], pred0[accepted]):
                formatting_rejections += 1

        if hit_eos:
            break

        stale = k - accepted
        if stale > 0:
            cache.crop(-stale)
            rollbacks += 1

        pending = pred_all[:, accepted : accepted + 1]
        aligner.advance_after_pass(k, accepted, pred0[accepted], committed_row0)

    out = torch.cat(committed_chunks, dim=1)
    stats = VerifyStats(
        output_tokens_incl_eos=len(committed_row0),
        draft_len=draft_len,
        passes=passes,
        total_proposed=total_proposed,
        total_accepted=total_accepted,
        rejections=rejections,
        formatting_rejections=formatting_rejections,
        rollbacks=rollbacks,
        accepted_per_pass=accepted_per_pass,
    )
    return out, stats


def _compact_left_padded_self_kv(
    cache,
    old_lens: list[int],
    old_max: int,
    accepted_counts: list[int],
    query_len: int,
) -> tuple[list[int], int]:
    """Per-row KV cache rollback & left-padded compaction for heterogeneous multi-clip batching.

    Before this call, `cache.self_attention_cache` has sequence length `old_max + query_len`:
      - For row i, previous valid KV entries live at [old_max - old_lens[i] : old_max] (len = old_lens[i])
      - New valid KV entries from this pass live at [old_max : old_max + 1 + accepted_counts[i]]
        (1 for pending/prompt-last + accepted_counts[i] accepted proposals; rejected tail is dropped!)
    Compacts each row's `new_len = old_lens[i] + 1 + accepted_counts[i]` valid entries right-aligned
    into a fresh buffer of length `new_max = max(new_lens)`, leaving cross_attention_cache untouched.
    """
    b = len(old_lens)
    new_lens = [old_lens[i] + 1 + accepted_counts[i] for i in range(b)]
    new_max = max(new_lens)
    self_cache = cache.self_attention_cache
    first_k = self_cache.layers[0].keys
    device = first_k.device

    # Precompute gather indices of shape (B, new_max) once for all decoder layers
    gather_idx = torch.zeros((b, new_max), dtype=torch.long, device=device)
    for i in range(b):
        ol = old_lens[i]
        nl = new_lens[i]
        pad_new = new_max - nl
        pad_old = old_max - ol
        # Valid entries for row i are contiguous in [pad_old : old_max + 1 + accepted_counts[i]]!
        # Wait: old_max - pad_old == ol, so [pad_old : pad_old + nl] == [pad_old : old_max + 1 + acc]!
        gather_idx[i, pad_new:] = torch.arange(pad_old, pad_old + nl, dtype=torch.long, device=device)

    for layer in self_cache.layers:
        # keys/values: (B, H, S, D)
        h, d = layer.keys.shape[1], layer.keys.shape[3]
        idx = gather_idx[:, None, :, None].expand(b, h, new_max, d)
        layer.keys = torch.gather(layer.keys, 2, idx)
        layer.values = torch.gather(layer.values, 2, idx)

    return new_lens, new_max


@torch.inference_mode()
def speculative_decode_heterogeneous_batch(
    model,
    head: CTCDraftHead,
    enc,
    attention_mask: torch.Tensor,
    prompt: torch.Tensor,
    stop_ids: set[int],
    window: int = 16,
    max_new_tokens: int = 448,
    tokenizer=None,
) -> tuple[list[list[int]], list[VerifyStats]]:
    """Real heterogeneous multi-clip speculative decoding with per-row KV rollback & realignment.

    Every row in the batch is a DIFFERENT utterance with its own draft, aligner, accepted count,
    EOS stopping point, and independent RoPE positions via left-padded self-attention KV compaction.
    Guaranteed exact greedy parity against batched D0 on every row.
    """
    b = prompt.shape[0]
    p_len = prompt.shape[1]
    device = prompt.device
    pad_tok = int(getattr(model.config, "pad_token_id", 0) or 0)

    packed, lengths = head.draft_greedy(enc.last_hidden_state, frame_mask=enc.attention_mask)
    packed_cpu = packed.cpu()
    lengths_cpu = lengths.cpu().tolist()

    aligners = [DraftAligner(packed_cpu[i, : lengths_cpu[i]].tolist(), tokenizer=tokenizer) for i in range(b)]
    committed: list[list[int]] = [[] for _ in range(b)]
    finished = [False] * b
    passes_per_row = [0] * b
    proposed_per_row = [0] * b
    accepted_per_row = [0] * b
    rejections_per_row = [0] * b
    fmt_rej_per_row = [0] * b
    rollbacks_per_row = [0] * b
    acc_hist: list[list[int]] = [[] for _ in range(b)]

    # --- Pass 0: Prompt (len P) + up to W draft tokens per row ---
    props = [aligners[i].next_window(window) for i in range(b)]
    k_lens = [len(p) for p in props]
    max_k = max(k_lens) if k_lens else 0
    q0 = p_len + max_k

    ids = torch.full((b, q0), pad_tok, dtype=torch.long, device=device)
    ids[:, :p_len] = prompt
    for i, pr in enumerate(props):
        if pr:
            ids[i, p_len : p_len + len(pr)] = torch.tensor(pr, dtype=torch.long, device=device)

    y = model(
        encoder_outputs=enc,
        attention_mask=attention_mask,
        decoder_input_ids=ids,
        cache=None,
        use_cache=True,
        return_dict=True,
    )
    cache = y.cache
    # Predictions at positions [p_len - 1 .. p_len + max_k - 1]
    preds = y.logits[:, p_len - 1 : p_len + max_k].argmax(dim=-1).cpu().tolist()

    pending_toks = [pad_tok] * b
    acc0 = [0] * b
    for i in range(b):
        passes_per_row[i] += 1
        k = k_lens[i]
        pr = props[i]
        pred_i = preds[i]
        acc = 0
        for j in range(k):
            if pred_i[j] == pr[j]:
                acc += 1
            else:
                break
        hit_eos = False
        for idx in range(acc + 1):
            tok = pred_i[idx]
            committed[i].append(tok)
            if tok in stop_ids:
                hit_eos = True
                acc = min(acc, idx)
                finished[i] = True
                break
        proposed_per_row[i] += k
        accepted_per_row[i] += acc
        acc_hist[i].append(acc)
        if not hit_eos and acc < k:
            rejections_per_row[i] += 1
            rollbacks_per_row[i] += 1
            if _is_formatting_mismatch(tokenizer, pr[acc], pred_i[acc]):
                fmt_rej_per_row[i] += 1
        acc0[i] = acc
        if not hit_eos:
            last_tok = pred_i[acc]
            pending_toks[i] = last_tok
            aligners[i].advance_after_pass(k, acc, last_tok, committed[i])

    # Compact Pass 0 cache: each row keeps prompt (p_len) + acc0[i] accepted drafts!
    # Notice: Pass 0 had [prompt (p_len), draft (max_k)] -> valid entries for row i are [0 : p_len + acc0[i]].
    cur_lens = [p_len + acc0[i] for i in range(b)]
    cur_max = max(cur_lens)
    if cur_max < q0 or any(l != cur_max for l in cur_lens):
        self_cache = cache.self_attention_cache
        gather_idx = torch.zeros((b, cur_max), dtype=torch.long, device=device)
        for i in range(b):
            nl = cur_lens[i]
            gather_idx[i, cur_max - nl :] = torch.arange(0, nl, dtype=torch.long, device=device)
        for layer in self_cache.layers:
            h, d = layer.keys.shape[1], layer.keys.shape[3]
            idx = gather_idx[:, None, :, None].expand(b, h, cur_max, d)
            layer.keys = torch.gather(layer.keys, 2, idx)
            layer.values = torch.gather(layer.values, 2, idx)

    # --- Subsequent passes: [pending_i, up to W drafts] with left-padded KV & per-row RoPE positions ---
    while not all(finished):
        if max(len(c) for c in committed) >= max_new_tokens:
            break

        props = [aligners[i].next_window(window) if not finished[i] else [] for i in range(b)]
        k_lens = [len(p) for p in props]
        max_k = max(k_lens) if k_lens else 0
        q_len = 1 + max_k

        ids = torch.full((b, q_len), pad_tok, dtype=torch.long, device=device)
        dec_mask = torch.zeros((b, cur_max + q_len), dtype=torch.long, device=device)
        dec_pos = torch.zeros((b, q_len), dtype=torch.long, device=device)

        for i in range(b):
            ids[i, 0] = pending_toks[i]
            pr = props[i]
            if pr:
                ids[i, 1 : 1 + len(pr)] = torch.tensor(pr, dtype=torch.long, device=device)
            nl = cur_lens[i]
            dec_mask[i, cur_max - nl : cur_max + q_len] = 1
            dec_pos[i] = torch.arange(nl, nl + q_len, dtype=torch.long, device=device)

        y = model(
            encoder_outputs=enc,
            attention_mask=attention_mask,
            decoder_input_ids=ids,
            decoder_attention_mask=dec_mask,
            decoder_position_ids=dec_pos,
            cache=cache,
            use_cache=True,
            return_dict=True,
        )
        cache = y.cache
        preds = y.logits.argmax(dim=-1).cpu().tolist()  # (B, q_len)

        step_acc = [0] * b
        for i in range(b):
            if finished[i]:
                continue
            passes_per_row[i] += 1
            k = k_lens[i]
            pr = props[i]
            pred_i = preds[i]
            acc = 0
            for j in range(k):
                if pred_i[j] == pr[j]:
                    acc += 1
                else:
                    break
            hit_eos = False
            for idx in range(acc + 1):
                tok = pred_i[idx]
                committed[i].append(tok)
                if tok in stop_ids:
                    hit_eos = True
                    acc = min(acc, idx)
                    finished[i] = True
                    break
            proposed_per_row[i] += k
            accepted_per_row[i] += acc
            acc_hist[i].append(acc)
            if not hit_eos and acc < k:
                rejections_per_row[i] += 1
                rollbacks_per_row[i] += 1
                if _is_formatting_mismatch(tokenizer, pr[acc], pred_i[acc]):
                    fmt_rej_per_row[i] += 1
            step_acc[i] = acc
            if not hit_eos:
                last_tok = pred_i[acc]
                pending_toks[i] = last_tok
                aligners[i].advance_after_pass(k, acc, last_tok, committed[i])

        if not all(finished):
            cur_lens, cur_max = _compact_left_padded_self_kv(cache, cur_lens, cur_max, step_acc, q_len)

    stats_list = [
        VerifyStats(
            output_tokens_incl_eos=len(committed[i]),
            draft_len=lengths_cpu[i],
            passes=passes_per_row[i],
            total_proposed=proposed_per_row[i],
            total_accepted=accepted_per_row[i],
            rejections=rejections_per_row[i],
            formatting_rejections=fmt_rej_per_row[i],
            rollbacks=rollbacks_per_row[i],
            accepted_per_pass=acc_hist[i],
        )
        for i in range(b)
    ]
    return committed, stats_list
