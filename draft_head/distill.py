"""Teacher greedy target distillation & encoder feature caching for Cohere Transcribe 2.0.

Generates exact raw-argmax teacher targets (matching D0 in oracle.py), extracts exact unpadded
encoder frame counts from encoder.attention_mask, quarantines CTC-infeasible clips (recording
exact rates rather than silently zeroing losses), and writes compact shards for fast training.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from draft_head.heads import min_ctc_frames

DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0"


@torch.inference_mode()
def batched_greedy_decode(
    model,
    enc,
    attention_mask: torch.Tensor,
    prompt: torch.Tensor,
    stop_ids: set[int],
    max_new_tokens: int = 448,
) -> list[list[int]]:
    """Exact batched raw-argmax greedy decoding (no beam search or logits processors).

    Returns for each row a list of generated token IDs INCLUDING the stopping EOS token.
    """
    b = prompt.shape[0]
    device = prompt.device
    cache = None
    ids = prompt
    finished = torch.zeros(b, dtype=torch.bool, device=device)
    eos_len = torch.full((b,), -1, dtype=torch.long, device=device)
    stop_tensor = torch.tensor(sorted(stop_ids), dtype=torch.long, device=device)
    trace: list[torch.Tensor] = []

    for step_idx in range(max_new_tokens):
        y = model(
            encoder_outputs=enc,
            attention_mask=attention_mask,
            decoder_input_ids=ids,
            cache=cache,
            use_cache=True,
            return_dict=True,
        )
        cache = y.cache
        next_tok = y.logits[:, -1:].argmax(dim=-1)
        trace.append(next_tok)
        is_stop = torch.isin(next_tok.squeeze(1), stop_tensor)
        newly_done = (~finished) & is_stop
        if newly_done.any():
            eos_len[newly_done] = step_idx + 1
            finished |= newly_done
        if finished.all():
            break
        ids = next_tok

    all_tokens = torch.cat(trace, dim=1).cpu()
    eos_len_cpu = eos_len.cpu().tolist()
    out: list[list[int]] = []
    for i in range(b):
        L = eos_len_cpu[i]
        if L < 0:
            # Hit max_new_tokens without EOS — mark by returning empty (caller quarantines)
            out.append([])
        else:
            out.append(all_tokens[i, :L].tolist())
    return out


def resample_to_16k_mono(wave: np.ndarray, sr: int) -> np.ndarray:
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim > 1:
        wave = wave.mean(axis=-1)
    if sr == 16000:
        return wave
    try:
        import soxr

        return soxr.resample(wave, sr, 16000).astype(np.float32)
    except ImportError:
        new_len = int(round(len(wave) * 16000 / sr))
        x_old = np.linspace(0.0, 1.0, len(wave), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        return np.interp(x_new, x_old, wave).astype(np.float32)


@torch.inference_mode()
def distill_examples(
    examples: Iterable[dict],
    out_dir: Path,
    model_id: str = DEFAULT_MODEL,
    language: str = "en",
    mode: str = "verbatim",
    batch_size: int = 16,
    max_audio_s: float = 35.0,
    shard_size: int = 512,
    shard_prefix: str = "",
    bucket_mult: int = 16,
    save_features: bool = True,
    max_examples: int | None = None,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Distill teacher targets (and optionally block-47 encoder hidden states) into shards.

    Each input example dict must have:
        - "id": str
        - "audio": np.ndarray (float32 1D)
        - "sampling_rate": int
        - optional "ref_text": str
    """
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(exist_ok=True)

    t0 = time.perf_counter()
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).eval().to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    vocab_size = model.get_output_embeddings().weight.shape[0]

    # Collect valid audio examples up to max_examples
    buffer: list[dict] = []
    manifest_records: list[dict] = []
    quarantine_records: list[dict] = []
    shard_items: list[dict] = []
    shard_idx = 0

    stats_counts = dict(
        total_seen=0,
        skipped_duration=0,
        skipped_audio_dup=0,
        skipped_no_eos=0,
        skipped_empty_text=0,
        kept_total=0,
        feasible_1x=0,
        feasible_2x=0,
        infeasible_1x=0,
        infeasible_2x=0,
        total_audio_s=0.0,
    )
    seen_audio_hashes: set[str] = set()

    def flush_shard():
        nonlocal shard_idx, shard_items
        if not shard_items:
            return
        prefix = f"{shard_prefix}_" if shard_prefix else ""
        shard_path = shards_dir / f"{prefix}shard_{shard_idx:04d}.pt"
        torch.save(shard_items, shard_path)
        shard_idx += 1
        shard_items = []

    def process_batch(batch: list[dict]):
        waves = [item["wave"] for item in batch]
        # Pad batch features through processor
        feats_list = [
            processor.apply_transcription_request(
                w, language=None if language == "auto" else language, transcript_mode=mode
            )
            for w in waves
        ]
        # Verify single chunk per clip and identical prompt tokens across batch
        max_mel = max(f["input_features"].shape[1] for f in feats_list)
        mel_dim = feats_list[0]["input_features"].shape[2]
        b = len(feats_list)
        input_features = torch.zeros((b, max_mel, mel_dim), dtype=dtype, device=device)
        attention_mask = torch.zeros((b, max_mel), dtype=torch.bool, device=device)
        prompts = []
        for i, f in enumerate(feats_list):
            if f["input_features"].shape[0] != 1:
                raise ValueError(f"Expected 1 audio chunk for {batch[i]['id']}, got {f['input_features'].shape[0]}")
            L = f["input_features"].shape[1]
            input_features[i, :L] = f["input_features"][0].to(device=device, dtype=dtype)
            if "attention_mask" in f:
                attention_mask[i, :L] = f["attention_mask"][0].to(device=device, dtype=torch.bool)
            else:
                attention_mask[i, :L] = True
            prompts.append(f["decoder_input_ids"][0].long())
        prompt = torch.stack(prompts, dim=0).to(device)

        enc = model.model.encoder(input_features, attention_mask=attention_mask, return_dict=True)
        frame_lens = enc.attention_mask.sum(dim=1).cpu().tolist()
        token_seqs = batched_greedy_decode(model, enc, attention_mask, prompt, stop_ids)

        for i, item in enumerate(batch):
            seq_incl_eos = token_seqs[i]
            T = int(frame_lens[i])
            if not seq_incl_eos:
                stats_counts["skipped_no_eos"] += 1
                quarantine_records.append(dict(id=item["id"], reason="no_eos", audio_s=item["audio_s"], frames=T))
                continue
            target_no_eos = seq_incl_eos[:-1]
            if len(target_no_eos) == 0:
                stats_counts["skipped_empty_text"] += 1
                quarantine_records.append(dict(id=item["id"], reason="empty_target", audio_s=item["audio_s"], frames=T))
                continue

            req = min_ctc_frames(target_no_eos)
            f1 = req <= T
            f2 = req <= 2 * T
            stats_counts["kept_total"] += 1
            stats_counts["total_audio_s"] += item["audio_s"]
            stats_counts["feasible_1x" if f1 else "infeasible_1x"] += 1
            stats_counts["feasible_2x" if f2 else "infeasible_2x"] += 1

            rec = dict(
                id=item["id"],
                audio_s=round(item["audio_s"], 4),
                frames=T,
                target_len=len(target_no_eos),
                eos_id=seq_incl_eos[-1],
                min_ctc_frames=req,
                feasible_1x=f1,
                feasible_2x=f2,
                target_ids=target_no_eos,
                ref_text=item.get("ref_text", ""),
                teacher_text=processor.tokenizer.decode(target_no_eos, skip_special_tokens=True),
            )
            manifest_records.append(rec)
            if not f1:
                quarantine_records.append(
                    dict(
                        id=item["id"],
                        reason="infeasible_2x" if not f2 else "infeasible_1x_only",
                        audio_s=round(item["audio_s"], 4),
                        frames=T,
                        target_len=len(target_no_eos),
                        min_ctc_frames=req,
                    )
                )

            if save_features and f2:
                # Only cache features for examples feasible at <=2x (usable by 1x and/or 2x heads)
                shard_items.append(
                    dict(
                        id=item["id"],
                        audio_hash=item["audio_hash"],
                        hidden=enc.last_hidden_state[i, :T].cpu().contiguous(),  # (T, 1280) bf16
                        target=torch.tensor(target_no_eos, dtype=torch.int32),
                        frames=T,
                        min_ctc_frames=req,
                        feasible_1x=f1,
                        feasible_2x=f2,
                        audio_s=item["audio_s"],
                    )
                )
                if len(shard_items) >= shard_size:
                    flush_shard()

    processed = 0
    bucket_cap = batch_size * max(1, bucket_mult)

    def drain_bucket(buf: list[dict]):
        nonlocal processed
        # Sort by audio duration to minimize padding waste in encoder & decoder batches
        buf.sort(key=lambda x: x["audio_s"])
        for start in range(0, len(buf), batch_size):
            chunk = buf[start : start + batch_size]
            process_batch(chunk)
            processed += len(chunk)
        elapsed = time.perf_counter() - t0
        print(
            f"[distill:{shard_prefix or 'main'}] {processed} clips ({stats_counts['total_audio_s']/3600:.2f}h audio) in {elapsed:.1f}s | "
            f"feasible_1x={stats_counts['feasible_1x']}/{stats_counts['kept_total']} "
            f"feasible_2x={stats_counts['feasible_2x']}/{stats_counts['kept_total']}",
            flush=True,
        )

    for ex in examples:
        if max_examples is not None and stats_counts["total_seen"] >= max_examples:
            break
        stats_counts["total_seen"] += 1
        wave = resample_to_16k_mono(ex["audio"], int(ex["sampling_rate"]))
        audio_s = len(wave) / 16000.0
        if audio_s <= 0.1 or audio_s > max_audio_s:
            stats_counts["skipped_duration"] += 1
            quarantine_records.append(dict(id=ex["id"], reason="duration", audio_s=round(audio_s, 4)))
            continue
        # Fast waveform fingerprint dedup (16-bit quantized PCM hash)
        pcm16 = np.clip(wave * 32767.0, -32768, 32767).astype(np.int16)
        ahash = hashlib.sha1(pcm16.tobytes()).hexdigest()[:16]
        if ahash in seen_audio_hashes:
            stats_counts["skipped_audio_dup"] += 1
            quarantine_records.append(dict(id=ex["id"], reason="audio_dup", audio_s=round(audio_s, 4)))
            continue
        seen_audio_hashes.add(ahash)
        buffer.append(dict(id=ex["id"], wave=wave, audio_s=audio_s, ref_text=ex.get("ref_text", ""), audio_hash=ahash))
        if len(buffer) >= bucket_cap:
            drain_bucket(buffer)
            buffer = []

    if buffer:
        drain_bucket(buffer)
    flush_shard()

    suffix = f"_{shard_prefix}" if shard_prefix else ""
    with (out_dir / f"manifest{suffix}.jsonl").open("w") as f:
        for r in manifest_records:
            f.write(json.dumps(r) + "\n")
    with (out_dir / f"quarantine{suffix}.jsonl").open("w") as f:
        for r in quarantine_records:
            f.write(json.dumps(r) + "\n")

    kept = max(1, stats_counts["kept_total"])
    summary = dict(
        model=model_id,
        language=language,
        mode=mode,
        vocab_size=vocab_size,
        num_shards=shard_idx,
        elapsed_s=round(time.perf_counter() - t0, 2),
        infeasible_1x_rate=round(stats_counts["infeasible_1x"] / kept, 5),
        infeasible_2x_rate=round(stats_counts["infeasible_2x"] / kept, 5),
        **stats_counts,
    )
    summary["total_audio_s"] = round(summary["total_audio_s"], 2)
    (out_dir / f"distill_summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(f"[distill:{shard_prefix or 'main'}] Summary:", json.dumps(summary, indent=2), flush=True)
    return summary
