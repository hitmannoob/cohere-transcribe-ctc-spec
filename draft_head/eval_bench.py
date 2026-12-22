"""Real end-to-end speculative decoding evaluation & latency benchmark for trained CTC draft heads."""
from __future__ import annotations

import csv
import json
import math
import random
import statistics as stats
import time
from pathlib import Path
from typing import Iterable

import torch

from draft_head.distill import DEFAULT_MODEL, resample_to_16k_mono
from draft_head.heads import load_draft_head, min_ctc_frames
from draft_head.verifier import (
    greedy_d0_decode,
    speculative_decode_b1,
    speculative_decode_replicated_batch,
)


def _quantile(xs: list[float], p: float) -> float:
    return sorted(xs)[max(0, math.ceil(len(xs) * p) - 1)]


@torch.inference_mode()
def evaluate_speculative_end_to_end(
    head_ckpt: Path,
    examples: Iterable[dict],
    out_dir: Path,
    model_id: str = DEFAULT_MODEL,
    language: str = "en",
    mode: str = "verbatim",
    windows: list[int] = (4, 8, 12, 16),
    batches: list[int] = (1, 8, 16, 32),
    max_quality_clips: int = 100,
    timing_clips: int = 6,
    warmup: int = 2,
    repeats: int = 8,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Runs two evaluations on real audio clips (never seen during training):
    1. Quality & Acceptance Sweep (B=1 across up to `max_quality_clips` clips):
       - Verifies 100% exact parity against greedy D0
       - Measures tokens/pass, accepted prefix lengths, acceptance rate, formatting rejection share,
         rollback frequency, and single-clip real wall-clock speedup.
    2. Batched Latency Sweep (`batches` × `windows` across `timing_clips` representative clips):
       - Interleaved CUDA-synced wall-clock timings for D0 vs real trained speculative decoding
         (both decoder+draft scope and full model scope).
    """
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).eval().to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    head, head_extra = load_draft_head(str(head_ckpt), device=device, dtype=dtype)
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    gpu_name = torch.cuda.get_device_name(0)

    def clock(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        val = fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1e3, val

    # Load audio clips
    clips: list[dict] = []
    for ex in examples:
        if len(clips) >= max_quality_clips:
            break
        wave = resample_to_16k_mono(ex["audio"], int(ex["sampling_rate"]))
        audio_s = len(wave) / 16000.0
        if 0.5 <= audio_s <= 35.0:
            clips.append(dict(id=ex["id"], wave=wave, audio_s=audio_s, ref_text=ex.get("ref_text", "")))

    if not clips:
        raise RuntimeError("No valid clips found for evaluation")

    print(
        f"[eval] GPU={gpu_name} | head={head.cfg.arch}_{head.cfg.upsample}x | "
        f"clips={len(clips)} | windows={list(windows)} | batches={list(batches)}",
        flush=True,
    )

    # Warm up CUDA kernels on clip 0
    f0 = processor.apply_transcription_request(
        clips[0]["wave"], language=None if language == "auto" else language, transcript_mode=mode
    ).to(device, dtype=dtype)
    enc0 = model.model.encoder(f0["input_features"], attention_mask=f0["attention_mask"], return_dict=True)
    _ = greedy_d0_decode(model, enc0, f0["attention_mask"], f0["decoder_input_ids"].long(), stop_ids)
    _ = speculative_decode_b1(
        model, head, enc0, f0["attention_mask"], f0["decoder_input_ids"].long(), stop_ids, window=windows[0]
    )
    del f0, enc0

    # --- Part 1: Full-corpus quality, parity & B=1 real speedup ---
    per_window_rows: dict[int, list[dict]] = {w: [] for w in windows}
    d0_times: list[float] = []
    enc_times: list[float] = []

    with (out_dir / "quality_clips.jsonl").open("w") as qf:
        for idx, clip in enumerate(clips):
            feat = processor.apply_transcription_request(
                clip["wave"], language=None if language == "auto" else language, transcript_mode=mode
            ).to(device, dtype=dtype)
            inp = feat["input_features"]
            mask = feat["attention_mask"]
            prompt = feat["decoder_input_ids"].long()

            enc_ms, enc = clock(lambda: model.model.encoder(inp, attention_mask=mask, return_dict=True))
            d0_ms, d0_ids = clock(lambda: greedy_d0_decode(model, enc, mask, prompt, stop_ids))
            enc_times.append(enc_ms)
            d0_times.append(d0_ms)

            n_tok = int(d0_ids.shape[1])
            frames = int(enc.last_hidden_state.shape[1])
            req_frames = min_ctc_frames(d0_ids[0, :-1].tolist())

            for w in windows:
                spec_ms, (spec_ids, st) = clock(
                    lambda: speculative_decode_b1(
                        model,
                        head,
                        enc,
                        mask,
                        prompt,
                        stop_ids,
                        window=w,
                        tokenizer=processor.tokenizer,
                        collect_stats=True,
                        sync_timers=False,
                    )
                )
                exact = bool(torch.equal(spec_ids, d0_ids))
                row = dict(
                    clip_idx=idx,
                    id=clip["id"],
                    audio_s=round(clip["audio_s"], 3),
                    window=w,
                    tokens_incl_eos=n_tok,
                    frames=frames,
                    min_ctc_frames=req_frames,
                    feasible_1x=req_frames <= frames,
                    feasible_2x=req_frames <= 2 * frames,
                    exact=exact,
                    passes=st.passes,
                    tokens_per_pass=round(st.tokens_per_pass, 3),
                    acceptance_rate=round(st.acceptance_rate, 4),
                    mean_accepted_prefix=round(st.mean_accepted_prefix, 3),
                    rejections=st.rejections,
                    formatting_rejections=st.formatting_rejections,
                    rollbacks=st.rollbacks,
                    enc_ms=round(enc_ms, 3),
                    d0_dec_ms=round(d0_ms, 3),
                    spec_dec_ms=round(spec_ms, 3),
                    d0_full_ms=round(enc_ms + d0_ms, 3),
                    spec_full_ms=round(enc_ms + spec_ms, 3),
                    dec_speedup=round(d0_ms / spec_ms, 4) if exact else None,
                    full_speedup=round((enc_ms + d0_ms) / (enc_ms + spec_ms), 4) if exact else None,
                )
                per_window_rows[w].append(row)
                qf.write(json.dumps(row) + "\n")

            if (idx + 1) % 25 == 0 or idx + 1 == len(clips):
                w_ref = windows[1] if len(windows) > 1 else windows[0]
                rs = per_window_rows[w_ref]
                ex_rate = sum(r["exact"] for r in rs) / len(rs)
                tpp = stats.mean(r["tokens_per_pass"] for r in rs)
                fsp = stats.mean(r["full_speedup"] for r in rs if r["full_speedup"] is not None)
                print(
                    f"[eval-quality] {idx+1}/{len(clips)} | W={w_ref}: exact={ex_rate:.1%} "
                    f"tok/pass={tpp:.2f} full_speedup={fsp:.2f}x",
                    flush=True,
                )

    quality_summary = {}
    for w, rows in per_window_rows.items():
        n_exact = sum(r["exact"] for r in rows)
        tot_rej = sum(r["rejections"] for r in rows)
        tot_fmt_rej = sum(r["formatting_rejections"] for r in rows)
        d0_dec_sum = sum(r["d0_dec_ms"] for r in rows)
        sp_dec_sum = sum(r["spec_dec_ms"] for r in rows)
        d0_full_sum = sum(r["d0_full_ms"] for r in rows)
        sp_full_sum = sum(r["spec_full_ms"] for r in rows)
        total_audio_s = sum(r["audio_s"] for r in rows)
        quality_summary[str(w)] = dict(
            clips=len(rows),
            exact_parity_rate=round(n_exact / len(rows), 5),
            mean_tokens_per_pass=round(stats.mean(r["tokens_per_pass"] for r in rows), 3),
            median_tokens_per_pass=round(stats.median(r["tokens_per_pass"] for r in rows), 3),
            mean_accepted_prefix=round(stats.mean(r["mean_accepted_prefix"] for r in rows), 3),
            mean_acceptance_rate=round(stats.mean(r["acceptance_rate"] for r in rows), 4),
            total_rejections=tot_rej,
            formatting_rejection_share=round(tot_fmt_rej / max(1, tot_rej), 4),
            aggregate_dec_speedup=round(d0_dec_sum / sp_dec_sum, 4) if n_exact == len(rows) else None,
            aggregate_full_speedup=round(d0_full_sum / sp_full_sum, 4) if n_exact == len(rows) else None,
            d0_audio_s_per_s=round(1000.0 * total_audio_s / d0_full_sum, 2),
            spec_audio_s_per_s=round(1000.0 * total_audio_s / sp_full_sum, 2),
            d0_p50_full_ms=round(stats.median(r["d0_full_ms"] for r in rows), 2),
            spec_p50_full_ms=round(stats.median(r["spec_full_ms"] for r in rows), 2),
        )

    # --- Part 2: Fixed active-batch latency sweep (short/medium/long clips) ---
    # Pick `timing_clips` evenly spaced by audio duration from the eval set
    sorted_clips = sorted(clips, key=lambda c: c["audio_s"])
    if len(sorted_clips) <= timing_clips:
        selected = sorted_clips
    else:
        idxs = [int(round(i * (len(sorted_clips) - 1) / max(1, timing_clips - 1))) for i in range(timing_clips)]
        selected = [sorted_clips[i] for i in idxs]

    rng = random.Random(41)
    batch_rows: list[dict] = []
    all_windows = [0] + sorted(set(windows))

    for clip_i, clip in enumerate(selected):
        feat = processor.apply_transcription_request(
            clip["wave"], language=None if language == "auto" else language, transcript_mode=mode
        ).to(device, dtype=dtype)
        for b in batches:
            f = feat["input_features"].expand(b, *feat["input_features"].shape[1:]).contiguous()
            mask = feat["attention_mask"].expand(b, *feat["attention_mask"].shape[1:]).contiguous()
            prompt = feat["decoder_input_ids"].expand(b, *feat["decoder_input_ids"].shape[1:]).contiguous().long()

            def encode():
                return model.model.encoder(f, attention_mask=mask, return_dict=True)

            enc = encode()
            ref = greedy_d0_decode(model, enc, mask, prompt, stop_ids)

            meas = {(w, sc): [] for w in all_windows for sc in ("decoder", "model")}
            exact_ok = {(w, sc): True for w in all_windows for sc in ("decoder", "model")}
            last_stats: dict[int, dict] = {}

            for trial in range(-warmup, repeats):
                cases = list(meas)
                rng.shuffle(cases)
                for w, sc in cases:
                    if w == 0:
                        ms, obs = clock(
                            lambda: greedy_d0_decode(model, enc if sc == "decoder" else encode(), mask, prompt, stop_ids)
                        )
                    else:
                        ms, (obs, st) = clock(
                            lambda: speculative_decode_replicated_batch(
                                model,
                                head,
                                enc if sc == "decoder" else encode(),
                                mask,
                                prompt,
                                stop_ids,
                                window=w,
                                tokenizer=processor.tokenizer,
                            )
                        )
                        last_stats[w] = dict(
                            passes=st.passes,
                            tokens_per_pass=round(st.tokens_per_pass, 3),
                            acceptance_rate=round(st.acceptance_rate, 4),
                            rollbacks=st.rollbacks,
                        )
                    if not torch.equal(obs, ref):
                        exact_ok[w, sc] = False
                    if trial >= 0:
                        meas[w, sc].append(ms)

            d0_dec_mean = stats.mean(meas[0, "decoder"])
            d0_mod_mean = stats.mean(meas[0, "model"])
            for w in all_windows:
                dec = meas[w, "decoder"]
                mod = meas[w, "model"]
                ok = exact_ok[0, "decoder"] and exact_ok[w, "decoder"] and exact_ok[0, "model"] and exact_ok[w, "model"]
                row = dict(
                    gpu=gpu_name,
                    clip_id=clip["id"],
                    audio_s=round(clip["audio_s"], 3),
                    batch=b,
                    window=w,
                    tokens_incl_eos=int(ref.shape[1]),
                    exact=ok,
                    passes=int(ref.shape[1]) if w == 0 else last_stats[w]["passes"],
                    tokens_per_pass=1.0 if w == 0 else last_stats[w]["tokens_per_pass"],
                    acceptance_rate=1.0 if w == 0 else last_stats[w]["acceptance_rate"],
                    rollbacks=0 if w == 0 else last_stats[w]["rollbacks"],
                    decoder_p50_ms=round(stats.median(dec), 3),
                    decoder_p95_ms=round(_quantile(dec, 0.95), 3),
                    model_p50_ms=round(stats.median(mod), 3),
                    model_p95_ms=round(_quantile(mod, 0.95), 3),
                    model_audio_s_per_s=round(1000.0 * b * clip["audio_s"] / stats.mean(mod), 2) if ok else "",
                    decoder_speedup=round(d0_dec_mean / stats.mean(dec), 4) if ok else "",
                    model_speedup=round(d0_mod_mean / stats.mean(mod), 4) if ok else "",
                )
                batch_rows.append(row)
                print(f"[eval-batch] {json.dumps(row)}", flush=True)

            del enc, ref, f, mask, prompt
            torch.cuda.empty_cache()

    with (out_dir / "batch_latency.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(batch_rows[0]))
        writer.writeheader()
        writer.writerows(batch_rows)

    # Aggregate batch speedups per (batch, window)
    batch_agg: dict[str, dict] = {}
    for b in batches:
        for w in windows:
            sub = [r for r in batch_rows if r["batch"] == b and r["window"] == w and r["exact"]]
            if not sub:
                continue
            batch_agg[f"B{b}_W{w}"] = dict(
                clips=len(sub),
                mean_dec_speedup=round(stats.mean(r["decoder_speedup"] for r in sub), 3),
                mean_model_speedup=round(stats.mean(r["model_speedup"] for r in sub), 3),
                mean_tokens_per_pass=round(stats.mean(r["tokens_per_pass"] for r in sub), 2),
                mean_audio_s_per_s=round(stats.mean(r["model_audio_s_per_s"] for r in sub), 1),
            )

    summary = dict(
        gpu=gpu_name,
        model=model_id,
        head_config=head.cfg.to_dict(),
        head_extra=head_extra,
        quality_b1=quality_summary,
        batch_latency_agg=batch_agg,
    )
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("[eval] Summary:", json.dumps(summary, indent=2), flush=True)
    return summary
