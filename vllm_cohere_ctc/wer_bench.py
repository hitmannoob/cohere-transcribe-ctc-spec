"""Standalone per-domain vLLM runner for formal WER & throughput verification under /usr/bin/python3."""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from vllm import LLM, SamplingParams

from vllm_cohere_ctc.bench import _build_prompts, _diff_stats, _read_stats, _resolve_v2_prompt_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-json", required=True, help="JSON list of {domain, pkl_path} entries")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-vllm")
    ap.add_argument("--use-spec", action="store_true")
    ap.add_argument("--ckpt-path", default="")
    ap.add_argument("--num-spec-tokens", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    args = ap.parse_args()

    manifest: list[dict] = json.loads(Path(args.manifest_json).read_text())
    sampling_params = SamplingParams(temperature=0.0, max_tokens=448)

    stats_path = "/tmp/vllm_wer_spec_stats.json"
    kwargs = dict(
        model=args.model,
        trust_remote_code=True,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.85,
        dtype="bfloat16",
    )
    if args.use_spec:
        if Path(stats_path).exists():
            Path(stats_path).unlink()
        kwargs["speculative_config"] = {
            "method": "cohere_ctc",
            "num_speculative_tokens": args.num_spec_tokens,
            "speculator_options": {"ckpt_path": args.ckpt_path, "stats_path": stats_path},
        }

    tag = f"spec_k{args.num_spec_tokens}" if args.use_spec else "baseline"
    print(f"\n=== Initializing vLLM WER engine ({tag}, max_num_seqs={args.max_num_seqs}) ===", flush=True)
    t_init = time.perf_counter()
    llm = LLM(**kwargs)
    init_s = time.perf_counter() - t_init
    print(f"[wer:{tag}] initialized in {init_s:.1f}s", flush=True)

    # Load first domain sample to resolve exact v2 prompt_token_ids & warm up
    with open(manifest[0]["pkl_path"], "rb") as f:
        first_wire = pickle.load(f)
    first_wave = np.frombuffer(first_wire[0]["pcm"], dtype=np.float32).copy()
    prompt_token_ids = _resolve_v2_prompt_ids(llm, args.model, first_wave, language="en", mode="verbatim")

    warm_clips = [
        dict(wave=np.frombuffer(c["pcm"], dtype=np.float32).copy())
        for c in first_wire[: min(16, len(first_wire))]
    ]
    _ = llm.generate(_build_prompts(warm_clips, prompt_token_ids), sampling_params, use_tqdm=False)
    torch.cuda.synchronize()
    del first_wire, warm_clips

    per_domain: dict[str, dict] = {}
    for entry in manifest:
        dom = entry["domain"]
        with open(entry["pkl_path"], "rb") as f:
            wire_clips: list[dict] = pickle.load(f)
        clips = [
            dict(
                id=c["id"],
                domain=dom,
                wave=np.frombuffer(c["pcm"], dtype=np.float32).copy(),
                audio_s=c["audio_s"],
                ref=c["ref"],
            )
            for c in wire_clips
        ]
        del wire_clips

        prompts = _build_prompts(clips, prompt_token_ids)
        total_audio_s = sum(c["audio_s"] for c in clips)
        st_before = _read_stats(stats_path) if args.use_spec else None

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        st_after = _read_stats(stats_path) if args.use_spec else None

        texts = [o.outputs[0].text for o in outputs]
        tok_ids = [list(o.outputs[0].token_ids) for o in outputs]
        tot_tokens = sum(len(t) for t in tok_ids)
        spec_stats = _diff_stats(st_after, st_before) if args.use_spec else None

        per_domain[dom] = dict(
            domain=dom,
            clips=len(clips),
            audio_s=round(total_audio_s, 2),
            wall_s=round(wall_s, 3),
            audio_s_per_s=round(total_audio_s / wall_s, 1),
            tok_per_s=round(tot_tokens / wall_s, 1),
            total_tokens=tot_tokens,
            spec_stats=spec_stats,
            texts=texts,
            tok_ids=tok_ids,
        )
        print(
            f"[wer:{tag}] {dom}: {len(clips)} clips ({total_audio_s/60:.1f} min) "
            f"in {wall_s:.2f}s ({total_audio_s/wall_s:.1f} audio-s/s)"
            + (
                f" | tok/step={spec_stats['mean_tok_per_verify_step']:.2f} acc={spec_stats['accept_rate']:.3f}"
                if spec_stats
                else ""
            ),
            flush=True,
        )
        del clips, prompts, outputs

    out = dict(
        tag=tag,
        gpu=torch.cuda.get_device_name(0),
        init_s=round(init_s, 2),
        max_num_seqs=args.max_num_seqs,
        num_spec_tokens=args.num_spec_tokens if args.use_spec else 0,
        prompt_token_ids=prompt_token_ids,
        domains=per_domain,
    )
    Path(args.out_json).write_text(json.dumps(out))

    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass


if __name__ == "__main__":
    main()
