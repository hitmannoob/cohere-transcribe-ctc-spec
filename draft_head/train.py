"""Train CTC draft heads from cached frozen encoder hidden states + teacher greedy targets.

Strictly quarantines infeasible examples (min_ctc_frames > scale * T) instead of silently zeroing
CTCLoss (zero_infinity=False), runs head forward in BF16 and CTCLoss in FP32 for stability.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from draft_head.heads import CTCDraftHead, DraftHeadConfig, ctc_greedy_collapse, save_draft_head


class CachedEncoderDataset(Dataset):
    def __init__(
        self,
        shard_dir: Path,
        upsample: int = 1,
        dedup: bool = True,
        exclude_token_sigs: set[tuple[int, ...]] | None = None,
        min_dedup_tokens: int = 6,
    ):
        self.items: list[dict] = []
        self.quarantined = 0
        self.dedup_stats = dict(audio_hash_dups=0, id_dups=0, token_seq_dups=0, val_leakage_removed=0)
        self.token_sigs: set[tuple[int, ...]] = set()
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()

        shard_paths = sorted((Path(shard_dir) / "shards").glob("*shard_*.pt"))
        if not shard_paths:
            raise FileNotFoundError(f"No *shard_*.pt found in {Path(shard_dir) / 'shards'}")
        flag = "feasible_1x" if upsample == 1 else "feasible_2x"
        for sp in shard_paths:
            shard = torch.load(sp, map_location="cpu", weights_only=True)
            for item in shard:
                if not item[flag]:
                    self.quarantined += 1
                    continue
                if dedup:
                    cid = item["id"]
                    if cid in seen_ids:
                        self.dedup_stats["id_dups"] += 1
                        continue
                    ahash = item.get("audio_hash")
                    if ahash and ahash in seen_hashes:
                        self.dedup_stats["audio_hash_dups"] += 1
                        continue
                    sig = tuple(item["target"].tolist())
                    if len(sig) >= min_dedup_tokens:
                        if exclude_token_sigs and sig in exclude_token_sigs:
                            self.dedup_stats["val_leakage_removed"] += 1
                            continue
                        if sig in self.token_sigs:
                            self.dedup_stats["token_seq_dups"] += 1
                            continue
                        self.token_sigs.add(sig)
                    seen_ids.add(cid)
                    if ahash:
                        seen_hashes.add(ahash)
                self.items.append(item)
        if not self.items:
            raise RuntimeError(f"Zero feasible items in {shard_dir} for upsample={upsample}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def collate_cached(batch: list[dict]) -> dict:
    # Sort descending by frame length for clean packing
    batch = sorted(batch, key=lambda x: x["frames"], reverse=True)
    b = len(batch)
    max_t = max(x["frames"] for x in batch)
    dim = batch[0]["hidden"].shape[-1]

    hidden = torch.zeros((b, max_t, dim), dtype=batch[0]["hidden"].dtype)
    mask = torch.zeros((b, max_t), dtype=torch.bool)
    frame_lens = torch.zeros((b,), dtype=torch.long)
    target_lens = torch.zeros((b,), dtype=torch.long)
    targets_flat: list[torch.Tensor] = []
    targets_list: list[list[int]] = []

    for i, x in enumerate(batch):
        t = int(x["frames"])
        hidden[i, :t] = x["hidden"]
        mask[i, :t] = True
        frame_lens[i] = t
        tgt = x["target"].long()
        target_lens[i] = tgt.numel()
        targets_flat.append(tgt)
        targets_list.append(tgt.tolist())

    return dict(
        hidden=hidden,
        mask=mask,
        frame_lens=frame_lens,
        targets_flat=torch.cat(targets_flat, dim=0),
        target_lens=target_lens,
        targets_list=targets_list,
    )


def _edit_distance(a: list[int], b: list[int]) -> int:
    # Standard O(min(m,n)) memory Levenshtein distance for token error rate (TER)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for ca in a:
        curr = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _prefix_match_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


@torch.inference_mode()
def evaluate_head(
    head: CTCDraftHead,
    loader: DataLoader,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    head.eval()
    total_loss = 0.0
    total_batches = 0
    total_edits = 0
    total_ref_tokens = 0
    exact_matches = 0
    prefix_lens: list[int] = []
    total_clips = 0

    for batch in loader:
        hidden = batch["hidden"].to(device=device, dtype=dtype, non_blocking=True)
        mask = batch["mask"].to(device=device, non_blocking=True)
        frame_lens = (batch["frame_lens"] * head.cfg.upsample).to(device=device)
        targets_flat = batch["targets_flat"].to(device=device)
        target_lens = batch["target_lens"].to(device=device)

        with torch.amp.autocast("cuda", dtype=dtype):
            logits, out_mask = head(hidden, mask)
        log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # (T, B, C)
        loss = F.ctc_loss(
            log_probs,
            targets_flat,
            frame_lens,
            target_lens,
            blank=head.cfg.blank_id,
            reduction="mean",
            zero_infinity=False,
        )
        total_loss += float(loss.item())
        total_batches += 1

        packed, pred_lens = ctc_greedy_collapse(logits, blank_id=head.cfg.blank_id, frame_mask=out_mask)
        packed_cpu = packed.cpu()
        pred_lens_cpu = pred_lens.cpu().tolist()
        for i, ref in enumerate(batch["targets_list"]):
            hyp = packed_cpu[i, : pred_lens_cpu[i]].tolist()
            total_clips += 1
            total_ref_tokens += len(ref)
            total_edits += _edit_distance(ref, hyp)
            if hyp == ref:
                exact_matches += 1
            prefix_lens.append(_prefix_match_len(ref, hyp))

    return dict(
        val_ctc_loss=round(total_loss / max(1, total_batches), 5),
        val_ter=round(total_edits / max(1, total_ref_tokens), 5),
        val_exact_match=round(exact_matches / max(1, total_clips), 5),
        val_mean_prefix_match=round(sum(prefix_lens) / max(1, len(prefix_lens)), 3),
        val_clips=total_clips,
    )


def train_draft_head(
    train_dir: Path,
    val_dir: Path,
    out_dir: Path,
    cfg: DraftHeadConfig,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    warmup_ratio: float = 0.05,
    grad_clip: float = 1.0,
    seed: int = 41,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_ds = CachedEncoderDataset(val_dir, upsample=cfg.upsample, dedup=True)
    train_ds = CachedEncoderDataset(
        train_dir, upsample=cfg.upsample, dedup=True, exclude_token_sigs=val_ds.token_sigs
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_cached, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_cached, num_workers=2, pin_memory=True
    )

    head = CTCDraftHead(cfg).to(device=device)
    n_params = sum(p.numel() for p in head.parameters())
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    print(
        f"[train] arch={cfg.arch} upsample={cfg.upsample}x params={n_params:,} | "
        f"train={len(train_ds)} (quarantined={train_ds.quarantined}, dedup={train_ds.dedup_stats}) "
        f"val={len(val_ds)} (quarantined={val_ds.quarantined}, dedup={val_ds.dedup_stats}) | "
        f"epochs={epochs} bs={batch_size} lr={lr}",
        flush=True,
    )

    t0 = time.perf_counter()
    best_ter = float("inf")
    best_metrics: dict = {}
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        head.train()
        ep_loss = 0.0
        n_steps = 0
        for batch in train_loader:
            hidden = batch["hidden"].to(device=device, dtype=dtype, non_blocking=True)
            mask = batch["mask"].to(device=device, non_blocking=True)
            frame_lens = (batch["frame_lens"] * cfg.upsample).to(device=device)
            targets_flat = batch["targets_flat"].to(device=device)
            target_lens = batch["target_lens"].to(device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                logits, _ = head(hidden, mask)
            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            loss = F.ctc_loss(
                log_probs,
                targets_flat,
                frame_lens,
                target_lens,
                blank=cfg.blank_id,
                reduction="mean",
                zero_infinity=False,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite CTCLoss at epoch {epoch}: {loss.item()}")
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(head.parameters(), grad_clip)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_steps += 1

        val_metrics = evaluate_head(head, val_loader, device=device, dtype=dtype)
        row = dict(
            epoch=epoch,
            train_ctc_loss=round(ep_loss / max(1, n_steps), 5),
            lr=round(sched.get_last_lr()[0], 7),
            elapsed_s=round(time.perf_counter() - t0, 1),
            **val_metrics,
        )
        history.append(row)
        print(f"[train] {json.dumps(row)}", flush=True)

        if val_metrics["val_ter"] < best_ter:
            best_ter = val_metrics["val_ter"]
            best_metrics = dict(row)
            save_draft_head(
                str(out_dir / "best.pt"),
                head,
                extra=dict(
                    best_metrics=best_metrics,
                    n_params=n_params,
                    train_clips=len(train_ds),
                    train_quarantined=train_ds.quarantined,
                ),
            )

    summary = dict(
        config=cfg.to_dict(),
        n_params=n_params,
        train_clips=len(train_ds),
        train_quarantined=train_ds.quarantined,
        train_dedup=train_ds.dedup_stats,
        val_clips=len(val_ds),
        val_quarantined=val_ds.quarantined,
        val_dedup=val_ds.dedup_stats,
        best=best_metrics,
        total_elapsed_s=round(time.perf_counter() - t0, 2),
        history=history,
    )
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
