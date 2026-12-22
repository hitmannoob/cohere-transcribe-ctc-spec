"""True Continuous-Batching Speculative Decoder (and Continuous D0 Baseline) for Cohere Transcribe 2.0.

Eliminates the static-batch straggler bottleneck:
  - Maintains up to `max_batch` active slots in the decoder pool.
  - Whenever ANY slot hits EOS, it is evicted immediately and replaced by the next queued clip
    via a lightweight mini-prefill, splicing its self-KV (left-padded) and cross-KV (right-padded)
    directly into the active EncoderDecoderCache without recomputing cross-attention for active slots.
  - Runs the EXACT same continuous-batching engine for both D0 (W=0) and Speculative (W>0) for a
    true apples-to-apples production serving comparison across B = 32, 16, 8, 4, 1.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import time
from pathlib import Path
from typing import Iterable

import torch

from draft_head.distill import DEFAULT_MODEL, resample_to_16k_mono
from draft_head.heads import CTCDraftHead, load_draft_head
from draft_head.verifier import DraftAligner, VerifyStats, _is_formatting_mismatch


@dataclass
class _PreparedClip:
    idx: int
    id: str
    domain: str
    audio_s: float
    enc_h: torch.Tensor  # (T, D) bf16 on GPU
    enc_len: int
    draft: list[int]  # collapsed CTC draft IDs


@dataclass
class _ActiveSlot:
    clip: _PreparedClip
    aligner: DraftAligner | None
    committed: list[int]
    pending: int
    self_len: int  # valid tokens currently in self_attention_cache
    passes: int = 0
    proposed: int = 0
    accepted: int = 0
    rejections: int = 0
    fmt_rejections: int = 0
    rollbacks: int = 0


def _splice_caches(
    decoder_config,
    old_cache,
    keep_indices: list[int],
    old_self_lens: list[int],
    old_self_max: int,
    old_step_acc: list[int],
    old_enc_lens: list[int],
    new_cache,
    new_indices: list[int],
    new_self_lens: list[int],
    new_enc_lens: list[int],
    device: str,
):
    """Build updated (EncoderDecoderCache, self_lens, self_max, enc_lens, enc_max) for surviving + new slots."""
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache

    n_keep = len(keep_indices)
    n_new = len(new_indices)
    b_total = n_keep + n_new
    assert b_total > 0

    # Fast path: same active rows, zero evictions, zero admissions -> only compact self_attention_cache in-place!
    if (
        old_cache is not None
        and n_new == 0
        and n_keep == len(old_self_lens)
        and keep_indices == list(range(n_keep))
    ):
        final_self_lens = [old_self_lens[i] + 1 + old_step_acc[i] for i in range(n_keep)]
        new_self_max = max(final_self_lens)
        gather_idx = torch.zeros((n_keep, new_self_max), dtype=torch.long, device=device)
        for i in range(n_keep):
            ol = old_self_lens[i]
            nl = final_self_lens[i]
            pad_old = old_self_max - ol
            pad_new = new_self_max - nl
            gather_idx[i, pad_new:] = torch.arange(pad_old, pad_old + nl, dtype=torch.long, device=device)
        for layer in old_cache.self_attention_cache.layers:
            h, d = layer.keys.shape[1], layer.keys.shape[3]
            idx = gather_idx[:, None, :, None].expand(n_keep, h, new_self_max, d)
            layer.keys = torch.gather(layer.keys, 2, idx)
            layer.values = torch.gather(layer.values, 2, idx)
        return old_cache, final_self_lens, new_self_max, list(old_enc_lens), max(old_enc_lens)

    src_cache = old_cache if old_cache is not None else new_cache
    n_layers = len(src_cache.self_attention_cache.layers)
    ref_self = src_cache.self_attention_cache.layers[0].keys
    ref_cross = src_cache.cross_attention_cache.layers[0].keys
    h_self, d_self = ref_self.shape[1], ref_self.shape[3]
    h_cross, d_cross = ref_cross.shape[1], ref_cross.shape[3]
    dtype = ref_self.dtype

    # Compute final self & cross lengths for each slot in the new active batch
    final_self_lens = [old_self_lens[p] + 1 + old_step_acc[p] for p in keep_indices] + list(new_self_lens)
    final_enc_lens = [old_enc_lens[p] for p in keep_indices] + list(new_enc_lens)
    new_self_max = max(final_self_lens)
    new_enc_max = max(final_enc_lens)

    out_self = DynamicCache(config=decoder_config)
    out_cross = DynamicCache(config=decoder_config)
    out_cache = EncoderDecoderCache(out_self, out_cross)

    for layer_idx in range(n_layers):
        k_self = torch.zeros((b_total, h_self, new_self_max, d_self), dtype=dtype, device=device)
        v_self = torch.zeros((b_total, h_self, new_self_max, d_self), dtype=dtype, device=device)
        k_cross = torch.zeros((b_total, h_cross, new_enc_max, d_cross), dtype=dtype, device=device)
        v_cross = torch.zeros((b_total, h_cross, new_enc_max, d_cross), dtype=dtype, device=device)

        dst = 0
        if n_keep > 0:
            ok_s = old_cache.self_attention_cache.layers[layer_idx].keys
            ov_s = old_cache.self_attention_cache.layers[layer_idx].values
            ok_c = old_cache.cross_attention_cache.layers[layer_idx].keys
            ov_c = old_cache.cross_attention_cache.layers[layer_idx].values
            for pos_in_old in keep_indices:
                ol = old_self_lens[pos_in_old]
                nl = ol + 1 + old_step_acc[pos_in_old]
                pad_old = old_self_max - ol
                pad_new = new_self_max - nl
                k_self[dst, :, pad_new:, :] = ok_s[pos_in_old, :, pad_old : pad_old + nl, :]
                v_self[dst, :, pad_new:, :] = ov_s[pos_in_old, :, pad_old : pad_old + nl, :]
                el = old_enc_lens[pos_in_old]
                k_cross[dst, :, :el, :] = ok_c[pos_in_old, :, :el, :]
                v_cross[dst, :, :el, :] = ov_c[pos_in_old, :, :el, :]
                dst += 1

        if n_new > 0:
            nk_s = new_cache.self_attention_cache.layers[layer_idx].keys
            nv_s = new_cache.self_attention_cache.layers[layer_idx].values
            nk_c = new_cache.cross_attention_cache.layers[layer_idx].keys
            nv_c = new_cache.cross_attention_cache.layers[layer_idx].values
            for j, pos_in_new in enumerate(new_indices):
                nl = new_self_lens[j]
                pad_new = new_self_max - nl
                k_self[dst, :, pad_new:, :] = nk_s[pos_in_new, :, :nl, :]
                v_self[dst, :, pad_new:, :] = nv_s[pos_in_new, :, :nl, :]
                el = new_enc_lens[j]
                k_cross[dst, :, :el, :] = nk_c[pos_in_new, :, :el, :]
                v_cross[dst, :, :el, :] = nv_c[pos_in_new, :, :el, :]
                dst += 1

        out_self.update(k_self, v_self, layer_idx)
        out_cross.update(k_cross, v_cross, layer_idx)
        out_cache.is_updated[layer_idx] = True

    return out_cache, final_self_lens, new_self_max, final_enc_lens, new_enc_max


@torch.inference_mode()
def run_continuous_decode(
    model,
    prepared_clips: list[_PreparedClip],
    prompt_1d: torch.Tensor,  # (P,) long on GPU
    stop_ids: set[int],
    max_batch: int = 32,
    window: int = 16,
    max_new_tokens: int = 448,
    tokenizer=None,
) -> tuple[dict[int, list[int]], dict[int, VerifyStats], dict]:
    """Run continuous-batching decode (W=0 for continuous D0, W>0 for continuous Speculative).

    Returns (outputs_by_clip_idx, stats_by_clip_idx, timing_breakdown).
    """
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput

    device = str(prompt_1d.device)
    p_len = int(prompt_1d.shape[0])
    pad_tok = int(getattr(model.config, "pad_token_id", 0) or 0)
    enc_dim = int(prepared_clips[0].enc_h.shape[-1])
    dec_dim = int(model.model.decoder.config.hidden_size)
    enc_dtype = prepared_clips[0].enc_h.dtype

    decoder = model.model.decoder
    proj_out = model.proj_out

    queue_idx = 0
    n_total = len(prepared_clips)
    results_toks: dict[int, list[int]] = {}
    results_stats: dict[int, VerifyStats] = {}

    active: list[_ActiveSlot] = []
    cache = None
    cur_self_lens: list[int] = []
    cur_self_max = 0
    cur_enc_lens: list[int] = []
    cur_enc_max = 0

    total_decode_steps = 0
    total_prefill_calls = 0
    slot_occupancy_sum = 0

    def admit_new(need: int):
        nonlocal queue_idx, total_prefill_calls
        new_slots: list[_ActiveSlot] = []
        new_indices_in_mini: list[int] = []
        new_self_lens: list[int] = []
        new_enc_lens: list[int] = []
        mini_cache = None

        # Pull up to `need` clips from queue; clips that finish on Pass 0 are immediately recorded
        batch_clips: list[_PreparedClip] = []
        while len(batch_clips) < need and queue_idx < n_total:
            batch_clips.append(prepared_clips[queue_idx])
            queue_idx += 1
        if not batch_clips:
            return None, [], [], [], []

        m = len(batch_clips)
        enc_lens_m = [c.enc_len for c in batch_clips]
        t_max = max(enc_lens_m)
        enc_h = torch.zeros((m, t_max, enc_dim), dtype=enc_dtype, device=device)
        enc_mask = torch.zeros((m, t_max), dtype=torch.long, device=device)
        for i, c in enumerate(batch_clips):
            enc_h[i, : c.enc_len] = c.enc_h
            enc_mask[i, : c.enc_len] = 1

        aligners = [DraftAligner(c.draft, tokenizer=tokenizer) if window > 0 else None for c in batch_clips]
        props = [al.next_window(window) if al is not None else [] for al in aligners]
        k_lens = [len(p) for p in props]
        max_k = max(k_lens) if k_lens else 0
        q0 = p_len + max_k

        ids = torch.full((m, q0), pad_tok, dtype=torch.long, device=device)
        ids[:, :p_len] = prompt_1d.unsqueeze(0)
        for i, pr in enumerate(props):
            if pr:
                ids[i, p_len : p_len + len(pr)] = torch.tensor(pr, dtype=torch.long, device=device)

        enc_out = CohereAsrV2EncoderModelOutput(last_hidden_state=enc_h, attention_mask=enc_mask.int())
        y = model(
            encoder_outputs=enc_out,
            decoder_input_ids=ids,
            cache=None,
            use_cache=True,
            return_dict=True,
        )
        preds = y.logits[:, p_len - 1 : p_len + max_k].argmax(dim=-1).cpu().tolist()
        mini_cache = y.cache
        total_prefill_calls += 1

        for i, c in enumerate(batch_clips):
            k = k_lens[i]
            pr = props[i]
            pred_i = preds[i]
            acc = 0
            for j in range(k):
                if pred_i[j] == pr[j]:
                    acc += 1
                else:
                    break
            committed: list[int] = []
            hit_eos = False
            for idx in range(acc + 1):
                tok = pred_i[idx]
                committed.append(tok)
                if tok in stop_ids:
                    hit_eos = True
                    acc = min(acc, idx)
                    break
            rej = 1 if (not hit_eos and acc < k) else 0
            fmt_rej = 1 if (rej and _is_formatting_mismatch(tokenizer, pr[acc], pred_i[acc])) else 0
            if hit_eos:
                results_toks[c.idx] = committed
                results_stats[c.idx] = VerifyStats(
                    output_tokens_incl_eos=len(committed),
                    draft_len=len(c.draft),
                    passes=1,
                    total_proposed=k,
                    total_accepted=acc,
                    rejections=rej,
                    formatting_rejections=fmt_rej,
                    rollbacks=rej,
                )
            else:
                last_tok = pred_i[acc]
                if aligners[i] is not None:
                    aligners[i].advance_after_pass(k, acc, last_tok, committed)
                slot = _ActiveSlot(
                    clip=c,
                    aligner=aligners[i],
                    committed=committed,
                    pending=last_tok,
                    self_len=p_len + acc,
                    passes=1,
                    proposed=k,
                    accepted=acc,
                    rejections=rej,
                    fmt_rejections=fmt_rej,
                    rollbacks=rej,
                )
                new_slots.append(slot)
                new_indices_in_mini.append(i)
                new_self_lens.append(p_len + acc)
                new_enc_lens.append(c.enc_len)

        return mini_cache, new_slots, new_indices_in_mini, new_self_lens, new_enc_lens

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Initial fill up to `max_batch`
    while len(active) < max_batch and queue_idx < n_total:
        need = max_batch - len(active)
        mc, nslots, nidx, nsl, nel = admit_new(need)
        if not nslots:
            continue
        if cache is None:
            cache, cur_self_lens, cur_self_max, cur_enc_lens, cur_enc_max = _splice_caches(
                decoder.config, None, [], [], 0, [], [], mc, nidx, nsl, nel, device
            )
            active = nslots
        else:
            keep = list(range(len(active)))
            zero_acc = [-1] * len(active)
            cache, cur_self_lens, cur_self_max, cur_enc_lens, cur_enc_max = _splice_caches(
                decoder.config, cache, keep, cur_self_lens, cur_self_max, zero_acc, cur_enc_lens, mc, nidx, nsl, nel, device
            )
            active.extend(nslots)

    # Continuous decode loop: evict finished slots & refill every step!
    while active:
        b = len(active)
        total_decode_steps += 1
        slot_occupancy_sum += b

        props = [s.aligner.next_window(window) if s.aligner is not None else [] for s in active]
        k_lens = [len(p) for p in props]
        max_k = max(k_lens) if k_lens else 0
        q_len = 1 + max_k

        ids = torch.full((b, q_len), pad_tok, dtype=torch.long, device=device)
        dec_mask = torch.zeros((b, cur_self_max + q_len), dtype=torch.long, device=device)
        dec_pos = torch.zeros((b, q_len), dtype=torch.long, device=device)
        cross_mask = torch.zeros((b, cur_enc_max), dtype=torch.long, device=device)
        # Lightweight dummy encoder_hidden_states (cross_attention_cache is already populated & updated)
        enc_h_dummy = torch.empty((b, cur_enc_max, dec_dim), dtype=enc_dtype, device=device)

        for i, s in enumerate(active):
            ids[i, 0] = s.pending
            pr = props[i]
            if pr:
                ids[i, 1 : 1 + len(pr)] = torch.tensor(pr, dtype=torch.long, device=device)
            nl = cur_self_lens[i]
            dec_mask[i, cur_self_max - nl : cur_self_max + q_len] = 1
            dec_pos[i] = torch.arange(nl, nl + q_len, dtype=torch.long, device=device)
            cross_mask[i, : cur_enc_lens[i]] = 1

        out = decoder(
            input_ids=ids,
            attention_mask=dec_mask,
            position_ids=dec_pos,
            encoder_hidden_states=enc_h_dummy,
            encoder_attention_mask=cross_mask,
            cache=cache,
            use_cache=True,
            return_dict=True,
        )
        logits = proj_out(out.last_hidden_state)
        preds = logits.argmax(dim=-1).cpu().tolist()
        cache = out.cache

        keep_indices: list[int] = []
        keep_slots: list[_ActiveSlot] = []
        step_acc = [0] * b

        for i, s in enumerate(active):
            s.passes += 1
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
                s.committed.append(tok)
                if tok in stop_ids:
                    hit_eos = True
                    acc = min(acc, idx)
                    break
            s.proposed += k
            s.accepted += acc
            if not hit_eos and acc < k:
                s.rejections += 1
                s.rollbacks += 1
                if _is_formatting_mismatch(tokenizer, pr[acc], pred_i[acc]):
                    s.fmt_rejections += 1
            step_acc[i] = acc

            if hit_eos or len(s.committed) >= max_new_tokens:
                results_toks[s.clip.idx] = s.committed
                results_stats[s.clip.idx] = VerifyStats(
                    output_tokens_incl_eos=len(s.committed),
                    draft_len=len(s.clip.draft),
                    passes=s.passes,
                    total_proposed=s.proposed,
                    total_accepted=s.accepted,
                    rejections=s.rejections,
                    formatting_rejections=s.fmt_rejections,
                    rollbacks=s.rollbacks,
                )
            else:
                last_tok = pred_i[acc]
                s.pending = last_tok
                s.self_len = cur_self_lens[i] + 1 + acc
                if s.aligner is not None:
                    s.aligner.advance_after_pass(k, acc, last_tok, s.committed)
                keep_indices.append(i)
                keep_slots.append(s)

        # Refill evicted slots from queue immediately!
        mc, nslots, nidx, nsl, nel = None, [], [], [], []
        if len(keep_slots) < max_batch and queue_idx < n_total:
            mc, nslots, nidx, nsl, nel = admit_new(max_batch - len(keep_slots))

        if keep_slots or nslots:
            cache, cur_self_lens, cur_self_max, cur_enc_lens, cur_enc_max = _splice_caches(
                decoder.config,
                cache if keep_slots else None,
                keep_indices,
                cur_self_lens,
                cur_self_max,
                step_acc,
                cur_enc_lens,
                mc,
                nidx,
                nsl,
                nel,
                device,
            )
            active = keep_slots + nslots
        else:
            active = []
            cache = None
            while len(active) < max_batch and queue_idx < n_total:
                mc, nslots, nidx, nsl, nel = admit_new(max_batch - len(active))
                if nslots:
                    cache, cur_self_lens, cur_self_max, cur_enc_lens, cur_enc_max = _splice_caches(
                        decoder.config, None, [], [], 0, [], [], mc, nidx, nsl, nel, device
                    )
                    active = nslots

    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1e3
    meta = dict(
        wall_ms=round(wall_ms, 2),
        decode_steps=total_decode_steps,
        prefill_calls=total_prefill_calls,
        mean_slot_occupancy=round(slot_occupancy_sum / max(1, total_decode_steps), 2),
    )
    return results_toks, results_stats, meta


@torch.inference_mode()
def benchmark_continuous_batching(
    head_ckpt: Path,
    examples: Iterable[dict],
    out_dir: Path,
    model_id: str = DEFAULT_MODEL,
    language: str = "en",
    mode: str = "verbatim",
    batches: list[int] = (32, 16, 8, 4, 1),
    window: int = 16,
    encode_batch_size: int = 32,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Apples-to-apples Continuous Batching benchmark: Continuous D0 vs Continuous Spec (W=16)
    across B = 32, 16, 8, 4, 1 on real diverse unseen multi-domain clips.
    """
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).eval().to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    head, _ = load_draft_head(str(head_ckpt), device=device, dtype=dtype)
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    gpu_name = torch.cuda.get_device_name(0)

    raw_clips: list[dict] = []
    for ex in examples:
        wave = resample_to_16k_mono(ex["audio"], int(ex["sampling_rate"]))
        dur = len(wave) / 16000.0
        if 0.5 <= dur <= 34.5:
            raw_clips.append(dict(id=str(ex["id"]), domain=ex.get("domain", "unk"), wave=wave, audio_s=dur))

    # Encode all clips in realistic batches of `encode_batch_size` and measure total encode + draft time
    # Sort slightly only for encoding efficiency, then shuffle order for realistic mixed continuous arrivals!
    raw_clips_sorted = sorted(raw_clips, key=lambda x: x["audio_s"])
    prepared: list[_PreparedClip] = []
    prompt_1d: torch.Tensor | None = None

    # Warmup encoder + head on first 4 clips
    warm_feats = [
        processor.apply_transcription_request(
            c["wave"], language=None if language == "auto" else language, transcript_mode=mode
        )
        for c in raw_clips_sorted[: min(4, len(raw_clips_sorted))]
    ]
    wmax = max(f["input_features"].shape[1] for f in warm_feats)
    wmel = warm_feats[0]["input_features"].shape[2]
    wf = torch.zeros((len(warm_feats), wmax, wmel), dtype=dtype, device=device)
    wm = torch.zeros((len(warm_feats), wmax), dtype=torch.bool, device=device)
    for i, f in enumerate(warm_feats):
        L = f["input_features"].shape[1]
        wf[i, :L] = f["input_features"][0].to(device=device, dtype=dtype)
        wm[i, :L] = f["attention_mask"][0].to(device=device, dtype=torch.bool)
    w_enc = model.model.encoder(wf, attention_mask=wm, return_dict=True)
    _ = head.draft_greedy(w_enc.last_hidden_state, frame_mask=w_enc.attention_mask)
    del wf, wm, w_enc

    torch.cuda.synchronize()
    t_enc_total = 0.0
    t_draft_total = 0.0
    for start in range(0, len(raw_clips_sorted), encode_batch_size):
        chunk = raw_clips_sorted[start : start + encode_batch_size]
        feats = [
            processor.apply_transcription_request(
                c["wave"], language=None if language == "auto" else language, transcript_mode=mode
            )
            for c in chunk
        ]
        if prompt_1d is None:
            prompt_1d = feats[0]["decoder_input_ids"][0].long().to(device)
        b = len(chunk)
        max_mel = max(f["input_features"].shape[1] for f in feats)
        mel_dim = feats[0]["input_features"].shape[2]
        inp = torch.zeros((b, max_mel, mel_dim), dtype=dtype, device=device)
        mask = torch.zeros((b, max_mel), dtype=torch.bool, device=device)
        for i, f in enumerate(feats):
            L = f["input_features"].shape[1]
            inp[i, :L] = f["input_features"][0].to(device=device, dtype=dtype)
            mask[i, :L] = f["attention_mask"][0].to(device=device, dtype=torch.bool)

        torch.cuda.synchronize()
        te0 = time.perf_counter()
        enc = model.model.encoder(inp, attention_mask=mask, return_dict=True)
        torch.cuda.synchronize()
        t_enc_total += (time.perf_counter() - te0) * 1e3

        td0 = time.perf_counter()
        packed, lengths = head.draft_greedy(enc.last_hidden_state, frame_mask=enc.attention_mask)
        torch.cuda.synchronize()
        t_draft_total += (time.perf_counter() - td0) * 1e3

        frame_lens = enc.attention_mask.sum(dim=1).cpu().tolist()
        packed_cpu = packed.cpu()
        lengths_cpu = lengths.cpu().tolist()
        for i, c in enumerate(chunk):
            T = int(frame_lens[i])
            prepared.append(
                _PreparedClip(
                    idx=len(prepared),
                    id=c["id"],
                    domain=c["domain"],
                    audio_s=c["audio_s"],
                    enc_h=enc.last_hidden_state[i, :T].contiguous(),
                    enc_len=T,
                    draft=packed_cpu[i, : lengths_cpu[i]].tolist(),
                )
            )
        del enc, inp, mask

    # Realistic mixed arrival order (not sorted by duration!)
    import random

    rng = random.Random(41)
    rng.shuffle(prepared)
    total_audio_s = sum(c.audio_s for c in prepared)

    print(
        f"[continuous] GPU={gpu_name} | clips={len(prepared)} ({total_audio_s/60:.1f} min) | "
        f"encode={t_enc_total:.1f} ms | draft_head={t_draft_total:.1f} ms | batches={list(batches)}",
        flush=True,
    )

    # Warm up continuous decode kernel on first 8 clips
    _ = run_continuous_decode(model, prepared[: min(8, len(prepared))], prompt_1d, stop_ids, max_batch=8, window=0)
    _ = run_continuous_decode(model, prepared[: min(8, len(prepared))], prompt_1d, stop_ids, max_batch=8, window=window)

    by_batch: dict[str, dict] = {}
    for b in batches:
        d0_toks, d0_stats, d0_meta = run_continuous_decode(
            model, prepared, prompt_1d, stop_ids, max_batch=b, window=0, tokenizer=processor.tokenizer
        )
        sp_toks, sp_stats, sp_meta = run_continuous_decode(
            model, prepared, prompt_1d, stop_ids, max_batch=b, window=window, tokenizer=processor.tokenizer
        )

        exact = sum(1 for c in prepared if sp_toks[c.idx] == d0_toks[c.idx])
        tot_tokens = sum(sp_stats[c.idx].output_tokens_incl_eos for c in prepared)
        tot_passes = sum(sp_stats[c.idx].passes for c in prepared)
        tot_prop = sum(sp_stats[c.idx].total_proposed for c in prepared)
        tot_acc = sum(sp_stats[c.idx].total_accepted for c in prepared)

        d0_dec_ms = d0_meta["wall_ms"]
        sp_dec_ms = sp_meta["wall_ms"] + t_draft_total
        d0_full_ms = t_enc_total + d0_dec_ms
        sp_full_ms = t_enc_total + sp_dec_ms

        row = dict(
            batch=b,
            clips=len(prepared),
            audio_min=round(total_audio_s / 60.0, 2),
            exact_clips=exact,
            exact_parity_rate=round(exact / len(prepared), 5),
            mean_tokens_per_pass=round(tot_tokens / max(1, tot_passes), 3),
            mean_accepted_prefix=round(tot_acc / max(1, tot_passes), 3),
            acceptance_rate=round(tot_acc / max(1, tot_prop), 4),
            encode_ms=round(t_enc_total, 1),
            draft_head_ms=round(t_draft_total, 1),
            d0_dec_ms=round(d0_dec_ms, 1),
            spec_dec_incl_draft_ms=round(sp_dec_ms, 1),
            d0_steps=d0_meta["decode_steps"],
            spec_steps=sp_meta["decode_steps"],
            d0_slot_occupancy=d0_meta["mean_slot_occupancy"],
            spec_slot_occupancy=sp_meta["mean_slot_occupancy"],
            dec_speedup=round(d0_dec_ms / sp_dec_ms, 3),
            full_speedup=round(d0_full_ms / sp_full_ms, 3),
            d0_audio_s_per_s=round(1000.0 * total_audio_s / d0_full_ms, 1),
            spec_audio_s_per_s=round(1000.0 * total_audio_s / sp_full_ms, 1),
        )
        by_batch[f"B{b}"] = row
        print(f"[continuous] {json.dumps(row)}", flush=True)

    summary = dict(
        gpu=gpu_name,
        clips=len(prepared),
        audio_min=round(total_audio_s / 60.0, 2),
        window=window,
        batches=list(batches),
        by_batch=by_batch,
    )
    (out_dir / "continuous_batch_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
