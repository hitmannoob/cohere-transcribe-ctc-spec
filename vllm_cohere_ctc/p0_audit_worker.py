"""Standalone vLLM worker for P0 numerical-correctness audit & baseline-vs-baseline BF16 variability.

Executed under /usr/bin/python3 inside vllm/vllm-openai:cohere-asr-v2.

Modes:
  - run_domains: run all domains in manifest (optionally shuffled within each domain, restoring
    original order in output) for baseline or speculative vLLM.
  - audit_logprobs: teacher-force exact shared prefix `prompt_ids + base_ids[:t_diff]` with
    `max_tokens=1, logprobs=20` on every mismatched clip to measure exact target logit margins
    `logp(top1) - logp(other)` and rank of the alternative token, plus optional B=1 check.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from vllm_cohere_ctc.bench import _build_prompts, _diff_stats, _read_stats, _resolve_v2_prompt_ids


def _run_domains(args: argparse.Namespace) -> None:
    manifest: list[dict] = json.loads(Path(args.manifest_json).read_text())
    sampling_params = SamplingParams(temperature=0.0, max_tokens=448)

    stats_path = "/tmp/vllm_p0_spec_stats.json"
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

    print(f"\n=== [p0-worker] Init {args.tag} (max_num_seqs={args.max_num_seqs}, spec={args.use_spec}) ===", flush=True)
    t_init = time.perf_counter()
    llm = LLM(**kwargs)
    init_s = time.perf_counter() - t_init
    print(f"[p0-worker:{args.tag}] initialized in {init_s:.1f}s", flush=True)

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

    # Run one or more passes (e.g. "ordered,shuffled") inside this engine
    passes = [p.strip() for p in args.passes.split(",") if p.strip()]
    out_paths = [p.strip() for p in args.out_jsons.split(",") if p.strip()]
    assert len(passes) == len(out_paths), f"passes={passes} vs out_jsons={out_paths}"

    for pass_mode, out_json in zip(passes, out_paths):
        per_domain: dict[str, dict] = {}
        for dom_i, entry in enumerate(manifest):
            dom = entry["domain"]
            with open(entry["pkl_path"], "rb") as f:
                wire_clips: list[dict] = pickle.load(f)
            clips = [
                dict(
                    id=c["id"],
                    domain=dom,
                    wave=np.frombuffer(c["pcm"], dtype=np.float32).copy(),
                    audio_s=c["audio_s"],
                )
                for c in wire_clips
            ]
            del wire_clips

            n = len(clips)
            order = list(range(n))
            if pass_mode == "shuffled":
                rng = random.Random(1000 + dom_i)
                rng.shuffle(order)
            elif pass_mode == "reversed":
                order.reverse()

            ordered_clips = [clips[i] for i in order]
            prompts = _build_prompts(ordered_clips, prompt_token_ids)
            total_audio_s = sum(c["audio_s"] for c in clips)
            st_before = _read_stats(stats_path) if args.use_spec else None

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            st_after = _read_stats(stats_path) if args.use_spec else None

            # Restore canonical clip order
            texts = [""] * n
            tok_ids: list[list[int]] = [[] for _ in range(n)]
            for out_idx, orig_idx in enumerate(order):
                texts[orig_idx] = outputs[out_idx].outputs[0].text
                tok_ids[orig_idx] = list(outputs[out_idx].outputs[0].token_ids)

            tot_tokens = sum(len(t) for t in tok_ids)
            spec_stats = _diff_stats(st_after, st_before) if args.use_spec else None

            per_domain[dom] = dict(
                domain=dom,
                clips=n,
                audio_s=round(total_audio_s, 2),
                wall_s=round(wall_s, 3),
                audio_s_per_s=round(total_audio_s / wall_s, 1),
                total_tokens=tot_tokens,
                spec_stats=spec_stats,
                texts=texts,
                tok_ids=tok_ids,
            )
            print(
                f"[p0-worker:{args.tag}:{pass_mode}] {dom}: {n} clips in {wall_s:.2f}s "
                f"({total_audio_s/wall_s:.1f} audio-s/s)",
                flush=True,
            )
            del clips, ordered_clips, prompts, outputs

        out = dict(
            tag=f"{args.tag}_{pass_mode}",
            gpu=torch.cuda.get_device_name(0),
            init_s=round(init_s, 2),
            max_num_seqs=args.max_num_seqs,
            num_spec_tokens=args.num_spec_tokens if args.use_spec else 0,
            prompt_token_ids=prompt_token_ids,
            domains=per_domain,
        )
        Path(out_json).write_text(json.dumps(out))

    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass


def _audit_logprobs(args: argparse.Namespace) -> None:
    """Teacher-force exact shared prefix up to first divergence `t_diff` for every mismatched clip."""
    cases: list[dict] = json.loads(Path(args.audit_cases_json).read_text())
    manifest: list[dict] = json.loads(Path(args.manifest_json).read_text())
    pkl_by_dom = {m["domain"]: m["pkl_path"] for m in manifest}

    # Load only the waveforms needed for audited clips
    needed_by_dom: dict[str, set[int]] = {}
    for c in cases:
        needed_by_dom.setdefault(c["domain"], set()).add(c["clip_idx"])

    waves: dict[tuple[str, int], np.ndarray] = {}
    for dom, idxs in needed_by_dom.items():
        with open(pkl_by_dom[dom], "rb") as f:
            wire_clips = pickle.load(f)
        for i in idxs:
            waves[(dom, i)] = np.frombuffer(wire_clips[i]["pcm"], dtype=np.float32).copy()
        del wire_clips

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print(f"\n=== [p0-audit] Teacher-forced logprobs audit on {len(cases)} divergence cases ===", flush=True)
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        max_num_seqs=64,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.85,
        dtype="bfloat16",
    )

    first_wave = next(iter(waves.values()))
    prompt_token_ids = _resolve_v2_prompt_ids(llm, args.model, first_wave, language="en", mode="verbatim")

    # 1. Teacher-forced 1-token forward at exact `t_diff` (top-20 logprobs)
    tf_prompts = []
    for c in cases:
        prefix = list(prompt_token_ids) + [int(x) for x in c["shared_prefix"]]
        tf_prompts.append(
            {
                "prompt_token_ids": prefix,
                "multi_modal_data": {"audio": (waves[(c["domain"], c["clip_idx"])], 16000.0)},
            }
        )

    sp_tf = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    tf_outputs = llm.generate(tf_prompts, sp_tf, use_tqdm=False)

    # 2. Also run full greedy decoding at B=1 (one clip at a time) for unique audited clips
    unique_keys = sorted({(c["domain"], c["clip_idx"]) for c in cases})
    b1_base_ids: dict[tuple[str, int], list[int]] = {}
    sp_full = SamplingParams(temperature=0.0, max_tokens=448)
    for dom, cidx in unique_keys:
        p = {
            "prompt_token_ids": prompt_token_ids,
            "multi_modal_data": {"audio": (waves[(dom, cidx)], 16000.0)},
        }
        out_b1 = llm.generate([p], sp_full, use_tqdm=False)[0]
        b1_base_ids[(dom, cidx)] = list(out_b1.outputs[0].token_ids)

    audited: list[dict] = []
    for c, out in zip(cases, tf_outputs):
        lp_dict = out.outputs[0].logprobs[0] if out.outputs[0].logprobs else {}
        # Sort top-k by rank (ascending)
        top_sorted = sorted(lp_dict.items(), key=lambda kv: kv[1].rank)
        top1_id = int(top_sorted[0][0]) if top_sorted else -1
        top1_lp = float(top_sorted[0][1].logprob) if top_sorted else float("nan")
        top2_id = int(top_sorted[1][0]) if len(top_sorted) > 1 else -1
        top2_lp = float(top_sorted[1][1].logprob) if len(top_sorted) > 1 else float("nan")
        top1_top2_margin = round(top1_lp - top2_lp, 6) if len(top_sorted) > 1 else None

        a_tok = int(c["tok_a"])
        b_tok = int(c["tok_b"])
        a_info = lp_dict.get(a_tok)
        b_info = lp_dict.get(b_tok)
        a_rank = int(a_info.rank) if a_info is not None else None
        b_rank = int(b_info.rank) if b_info is not None else None
        a_lp = float(a_info.logprob) if a_info is not None else None
        b_lp = float(b_info.logprob) if b_info is not None else None
        pair_gap = round(abs(a_lp - b_lp), 6) if (a_lp is not None and b_lp is not None) else None

        b1_ids = b1_base_ids[(c["domain"], c["clip_idx"])]
        b1_tok_at_t = int(b1_ids[c["t_diff"]]) if c["t_diff"] < len(b1_ids) else -1

        audited.append(
            dict(
                **{k: v for k, v in c.items() if k != "shared_prefix"},
                tok_a_str=tok.decode([a_tok], skip_special_tokens=False) if a_tok >= 0 else "<END>",
                tok_b_str=tok.decode([b_tok], skip_special_tokens=False) if b_tok >= 0 else "<END>",
                top1_id=top1_id,
                top1_str=tok.decode([top1_id], skip_special_tokens=False) if top1_id >= 0 else "<NONE>",
                top1_lp=round(top1_lp, 6),
                top2_id=top2_id,
                top2_str=tok.decode([top2_id], skip_special_tokens=False) if top2_id >= 0 else "<NONE>",
                top2_lp=round(top2_lp, 6),
                top1_top2_margin=top1_top2_margin,
                tok_a_rank=a_rank,
                tok_b_rank=b_rank,
                tok_a_lp=round(a_lp, 6) if a_lp is not None else None,
                tok_b_lp=round(b_lp, 6) if b_lp is not None else None,
                pair_logit_gap=pair_gap,
                b1_base_tok_at_t=b1_tok_at_t,
                b1_agrees_with_a=(b1_tok_at_t == a_tok),
                b1_agrees_with_b=(b1_tok_at_t == b_tok),
            )
        )

    Path(args.out_jsons).write_text(json.dumps(audited, indent=2))
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run_domains", "audit_logprobs"], required=True)
    ap.add_argument("--manifest-json", required=True)
    ap.add_argument("--out-jsons", required=True)
    ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-vllm")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--passes", default="ordered")
    ap.add_argument("--use-spec", action="store_true")
    ap.add_argument("--ckpt-path", default="")
    ap.add_argument("--num-spec-tokens", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--audit-cases-json", default="")
    args = ap.parse_args()

    if args.mode == "run_domains":
        _run_domains(args)
    else:
        _audit_logprobs(args)


if __name__ == "__main__":
    main()
