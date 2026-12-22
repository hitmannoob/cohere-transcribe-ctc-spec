"""100-hour multi-domain heterogeneous batched benchmark + 50-clip B=1,4,8,16,32 latency sweep."""
from __future__ import annotations

import csv
import json
import math
import random
import statistics as stats
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import torch

from draft_head.distill import DEFAULT_MODEL, batched_greedy_decode, resample_to_16k_mono
from draft_head.heads import load_draft_head
from draft_head.verifier import (
    greedy_d0_decode,
    speculative_decode_heterogeneous_batch,
    speculative_decode_replicated_batch,
)


def _quantile(xs: list[float], p: float) -> float:
    return sorted(xs)[max(0, math.ceil(len(xs) * p) - 1)]


@torch.inference_mode()
def benchmark_heterogeneous_stream(
    head_ckpt: Path,
    examples: Iterable[dict],
    out_dir: Path,
    worker_tag: str = "w0",
    model_id: str = DEFAULT_MODEL,
    language: str = "en",
    mode: str = "verbatim",
    batch_size: int = 32,
    window: int = 16,
    bucket_mult: int = 16,
    max_examples: int | None = None,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Runs BOTH batched D0 and heterogeneous batched speculative decoding on every clip.

    Groups clips in length-sorted buckets of `batch_size * bucket_mult` for realistic serving
    efficiency, checks exact token-for-token parity on EVERY clip, and records per-domain metrics.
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

    def clock(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        val = fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1e3, val

    # Aggregate counters (global + per domain)
    def make_acc():
        return dict(
            clips=0,
            exact_clips=0,
            audio_s=0.0,
            tokens=0,
            passes=0,
            proposed=0,
            accepted=0,
            rejections=0,
            fmt_rejections=0,
            rollbacks=0,
            enc_ms=0.0,
            d0_dec_ms=0.0,
            spec_dec_ms=0.0,
        )

    global_acc = make_acc()
    domain_acc: dict[str, dict] = defaultdict(make_acc)
    mismatch_samples: list[dict] = []
    t0 = time.perf_counter()
    warmed = False

    def process_batch(chunk: list[dict]):
        nonlocal warmed
        b = len(chunk)
        feats_list = [
            processor.apply_transcription_request(
                item["wave"], language=None if language == "auto" else language, transcript_mode=mode
            )
            for item in chunk
        ]
        max_mel = max(f["input_features"].shape[1] for f in feats_list)
        mel_dim = feats_list[0]["input_features"].shape[2]
        input_features = torch.zeros((b, max_mel, mel_dim), dtype=dtype, device=device)
        attention_mask = torch.zeros((b, max_mel), dtype=torch.bool, device=device)
        prompts = []
        for i, f in enumerate(feats_list):
            L = f["input_features"].shape[1]
            input_features[i, :L] = f["input_features"][0].to(device=device, dtype=dtype)
            if "attention_mask" in f:
                attention_mask[i, :L] = f["attention_mask"][0].to(device=device, dtype=torch.bool)
            else:
                attention_mask[i, :L] = True
            prompts.append(f["decoder_input_ids"][0].long())
        prompt = torch.stack(prompts, dim=0).to(device)

        if not warmed:
            enc_w = model.model.encoder(input_features, attention_mask=attention_mask, return_dict=True)
            _ = batched_greedy_decode(model, enc_w, attention_mask, prompt, stop_ids)
            _ = speculative_decode_heterogeneous_batch(
                model, head, enc_w, attention_mask, prompt, stop_ids, window=window, tokenizer=processor.tokenizer
            )
            del enc_w
            warmed = True

        enc_ms, enc = clock(lambda: model.model.encoder(input_features, attention_mask=attention_mask, return_dict=True))
        d0_ms, d0_seqs = clock(lambda: batched_greedy_decode(model, enc, attention_mask, prompt, stop_ids))
        spec_ms, (spec_seqs, st_list) = clock(
            lambda: speculative_decode_heterogeneous_batch(
                model, head, enc, attention_mask, prompt, stop_ids, window=window, tokenizer=processor.tokenizer
            )
        )

        # Attribute batch GPU time proportionally to each clip (so per-domain speedups are accurate)
        per_clip_enc = enc_ms / b
        per_clip_d0 = d0_ms / b
        per_clip_spec = spec_ms / b

        for i, item in enumerate(chunk):
            dom = item["domain"]
            d0_seq = d0_seqs[i]
            sp_seq = spec_seqs[i]
            if not d0_seq:
                continue  # skipped no_eos clip
            ok = sp_seq == d0_seq
            st = st_list[i]
            if not ok and len(mismatch_samples) < 20:
                mismatch_samples.append(
                    dict(id=item["id"], domain=dom, d0_len=len(d0_seq), spec_len=len(sp_seq), d0_head=d0_seq[:10], spec_head=sp_seq[:10])
                )
            for acc in (global_acc, domain_acc[dom]):
                acc["clips"] += 1
                acc["exact_clips"] += int(ok)
                acc["audio_s"] += item["audio_s"]
                acc["tokens"] += st.output_tokens_incl_eos
                acc["passes"] += st.passes
                acc["proposed"] += st.total_proposed
                acc["accepted"] += st.total_accepted
                acc["rejections"] += st.rejections
                acc["fmt_rejections"] += st.formatting_rejections
                acc["rollbacks"] += st.rollbacks
                acc["enc_ms"] += per_clip_enc
                acc["d0_dec_ms"] += per_clip_d0
                acc["spec_dec_ms"] += per_clip_spec

        del enc, input_features, attention_mask, prompt

    buf: list[dict] = []
    bucket_cap = batch_size * max(1, bucket_mult)
    seen = 0

    def drain(b_items: list[dict]):
        b_items.sort(key=lambda x: x["audio_s"])
        for start in range(0, len(b_items), batch_size):
            process_batch(b_items[start : start + batch_size])
        elapsed = time.perf_counter() - t0
        g = global_acc
        d0_full = g["enc_ms"] + g["d0_dec_ms"]
        sp_full = g["enc_ms"] + g["spec_dec_ms"]
        print(
            f"[100h:{worker_tag}] clips={g['clips']} ({g['audio_s']/3600:.2f}h) in {elapsed:.0f}s | "
            f"exact={g['exact_clips']}/{g['clips']} ({100*g['exact_clips']/max(1,g['clips']):.2f}%) | "
            f"tok/pass={g['tokens']/max(1,g['passes']):.2f} | "
            f"dec={g['d0_dec_ms']/max(1e-6,g['spec_dec_ms']):.2f}x full={d0_full/max(1e-6,sp_full):.2f}x | "
            f"spec_rt={1000*g['audio_s']/max(1e-6,sp_full):.0f} audio-s/s",
            flush=True,
        )

    for ex in examples:
        if max_examples is not None and seen >= max_examples:
            break
        seen += 1
        wave = resample_to_16k_mono(ex["audio"], int(ex["sampling_rate"]))
        audio_s = len(wave) / 16000.0
        if audio_s < 0.4 or audio_s > 34.5:
            continue
        cid = str(ex["id"])
        dom = ex.get("domain") or cid.split("_")[0]
        buf.append(dict(id=cid, domain=dom, wave=wave, audio_s=audio_s))
        if len(buf) >= bucket_cap:
            drain(buf)
            buf = []

    if buf:
        drain(buf)

    def finalize(a: dict) -> dict:
        d0_full = a["enc_ms"] + a["d0_dec_ms"]
        sp_full = a["enc_ms"] + a["spec_dec_ms"]
        return dict(
            clips=a["clips"],
            exact_clips=a["exact_clips"],
            exact_parity_rate=round(a["exact_clips"] / max(1, a["clips"]), 6),
            audio_hours=round(a["audio_s"] / 3600.0, 3),
            audio_s=round(a["audio_s"], 2),
            tokens_total=a["tokens"],
            passes_total=a["passes"],
            mean_tokens_per_pass=round(a["tokens"] / max(1, a["passes"]), 3),
            mean_accepted_prefix=round(a["accepted"] / max(1, a["passes"]), 3),
            acceptance_rate=round(a["accepted"] / max(1, a["proposed"]), 4),
            formatting_rejection_share=round(a["fmt_rejections"] / max(1, a["rejections"]), 4),
            enc_s=round(a["enc_ms"] / 1000.0, 2),
            d0_dec_s=round(a["d0_dec_ms"] / 1000.0, 2),
            spec_dec_s=round(a["spec_dec_ms"] / 1000.0, 2),
            dec_speedup=round(a["d0_dec_ms"] / max(1e-6, a["spec_dec_ms"]), 4),
            full_speedup=round(d0_full / max(1e-6, sp_full), 4),
            d0_audio_s_per_s=round(1000.0 * a["audio_s"] / max(1e-6, d0_full), 1),
            spec_audio_s_per_s=round(1000.0 * a["audio_s"] / max(1e-6, sp_full), 1),
        )

    summary = dict(
        worker=worker_tag,
        gpu=gpu_name,
        batch_size=batch_size,
        window=window,
        elapsed_s=round(time.perf_counter() - t0, 1),
        overall=finalize(global_acc),
        raw_counts=global_acc,
        by_domain={k: finalize(v) for k, v in sorted(domain_acc.items())},
        by_domain_raw={k: v for k, v in sorted(domain_acc.items())},
        mismatch_samples=mismatch_samples,
    )
    (out_dir / f"bench100h_{worker_tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"[100h:{worker_tag}] DONE:", json.dumps(summary["overall"], indent=2), flush=True)
    return summary


@torch.inference_mode()
def benchmark_50clip_batches(
    head_ckpt: Path,
    examples: Iterable[dict],
    out_dir: Path,
    model_id: str = DEFAULT_MODEL,
    language: str = "en",
    mode: str = "verbatim",
    batches: list[int] = (1, 4, 8, 16, 32),
    window: int = 16,
    warmup: int = 1,
    repeats: int = 3,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Replicated active-batch latency & speedup sweep across ALL 5 batch sizes (1,4,8,16,32) on 50 diverse clips."""
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).eval().to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    head, _ = load_draft_head(str(head_ckpt), device=device, dtype=dtype)
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    gpu_name = torch.cuda.get_device_name(0)

    def clock(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        val = fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1e3, val

    clips = []
    for ex in examples:
        wave = resample_to_16k_mono(ex["audio"], int(ex["sampling_rate"]))
        dur = len(wave) / 16000.0
        if 0.5 <= dur <= 34.5:
            clips.append(dict(id=str(ex["id"]), domain=ex.get("domain", str(ex["id"]).split("_")[0]), wave=wave, audio_s=dur))

    rng = random.Random(41)
    rows: list[dict] = []
    t0 = time.perf_counter()

    for ci, clip in enumerate(clips):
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

            meas = {(w, sc): [] for w in (0, window) for sc in ("decoder", "model")}
            ok_all = True
            last_st = None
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
                        last_st = st
                    if not torch.equal(obs, ref):
                        ok_all = False
                    if trial >= 0:
                        meas[w, sc].append(ms)

            d0_dec = stats.mean(meas[0, "decoder"])
            sp_dec = stats.mean(meas[window, "decoder"])
            d0_mod = stats.mean(meas[0, "model"])
            sp_mod = stats.mean(meas[window, "model"])
            rows.append(
                dict(
                    gpu=gpu_name,
                    clip_id=clip["id"],
                    domain=clip["domain"],
                    audio_s=round(clip["audio_s"], 3),
                    batch=b,
                    window=window,
                    tokens_incl_eos=int(ref.shape[1]),
                    exact=ok_all,
                    passes=last_st.passes,
                    tokens_per_pass=round(last_st.tokens_per_pass, 3),
                    accepted_prefix=round(last_st.mean_accepted_prefix, 3),
                    acceptance_rate=round(last_st.acceptance_rate, 4),
                    d0_dec_ms=round(d0_dec, 3),
                    spec_dec_ms=round(sp_dec, 3),
                    d0_model_ms=round(d0_mod, 3),
                    spec_model_ms=round(sp_mod, 3),
                    dec_speedup=round(d0_dec / sp_dec, 4) if ok_all else None,
                    model_speedup=round(d0_mod / sp_mod, 4) if ok_all else None,
                    d0_audio_s_per_s=round(1000.0 * b * clip["audio_s"] / d0_mod, 1),
                    spec_audio_s_per_s=round(1000.0 * b * clip["audio_s"] / sp_mod, 1),
                )
            )
            del enc, ref, f, mask, prompt
        if (ci + 1) % 10 == 0 or ci + 1 == len(clips):
            print(f"[50clip-batches] {ci+1}/{len(clips)} clips done in {time.perf_counter()-t0:.0f}s", flush=True)

    with (out_dir / "batch_50clips.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    agg = {}
    for b in batches:
        sub = [r for r in rows if r["batch"] == b]
        n_ex = sum(r["exact"] for r in sub)
        d0_d = sum(r["d0_dec_ms"] for r in sub)
        sp_d = sum(r["spec_dec_ms"] for r in sub)
        d0_m = sum(r["d0_model_ms"] for r in sub)
        sp_m = sum(r["spec_model_ms"] for r in sub)
        tot_aud = sum(r["audio_s"] * b for r in sub)
        agg[f"B{b}"] = dict(
            clips=len(sub),
            exact_rate=round(n_ex / max(1, len(sub)), 5),
            mean_tokens_per_pass=round(stats.mean(r["tokens_per_pass"] for r in sub), 3),
            mean_accepted_prefix=round(stats.mean(r["accepted_prefix"] for r in sub), 3),
            agg_dec_speedup=round(d0_d / sp_d, 4),
            agg_model_speedup=round(d0_m / sp_m, 4),
            p50_d0_model_ms=round(stats.median(r["d0_model_ms"] for r in sub), 2),
            p50_spec_model_ms=round(stats.median(r["spec_model_ms"] for r in sub), 2),
            p95_d0_model_ms=round(_quantile([r["d0_model_ms"] for r in sub], 0.95), 2),
            p95_spec_model_ms=round(_quantile([r["spec_model_ms"] for r in sub], 0.95), 2),
            d0_audio_s_per_s=round(1000.0 * tot_aud / d0_m, 1),
            spec_audio_s_per_s=round(1000.0 * tot_aud / sp_m, 1),
        )

    summary = dict(gpu=gpu_name, clips=len(clips), window=window, batches=list(batches), by_batch=agg)
    (out_dir / "batch_50clips_summary.json").write_text(json.dumps(summary, indent=2))
    print("[50clip-batches] Summary:", json.dumps(summary, indent=2), flush=True)
    return summary
