"""Standalone vLLM benchmark runner executed under /usr/bin/python3 inside vllm/vllm-openai:cohere-asr-v2."""
from __future__ import annotations

import argparse
import inspect
import json
import pickle
import statistics as stats
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def _resolve_v2_prompt_ids(
    llm: LLM,
    model_id: str,
    sample_wave: np.ndarray,
    language: str = "en",
    mode: str = "verbatim",
) -> list[int]:
    """Resolve the exact Cohere Transcribe 2.0 vLLM decoder prompt_token_ids."""
    from vllm.config.speech_to_text import SpeechToTextParams
    import vllm.model_executor.models.cohere_asr as cohere_asr_mod

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    cls = getattr(cohere_asr_mod, "CohereAsrV2ForConditionalGeneration", None) or getattr(
        cohere_asr_mod, "CohereAsrForConditionalGeneration", None
    )
    if cls is not None and hasattr(cls, "get_generation_prompt"):
        vllm_cfg = getattr(llm.llm_engine, "vllm_config", None)
        mc = vllm_cfg.model_config if vllm_cfg is not None else llm.llm_engine.model_config
        stt_cfg = cls.get_speech_to_text_config(mc, "transcribe")
        stt_fields = set(inspect.signature(SpeechToTextParams).parameters)
        sp_kw = dict(
            audio=sample_wave,
            stt_config=stt_cfg,
            model_config=mc,
            language=language,
            task_type="transcribe",
        )
        if "transcript_mode" in stt_fields:
            sp_kw["transcript_mode"] = mode
        res = cls.get_generation_prompt(SpeechToTextParams(**sp_kw))
        if isinstance(res, dict) and "prompt_token_ids" in res:
            ids = [int(x) for x in res["prompt_token_ids"]]
            print(
                f"[vllm-prompt] exact vLLM v2 prompt_token_ids={ids} "
                f"decoded={tok.decode(ids, skip_special_tokens=False)!r}",
                flush=True,
            )
            return ids

    raise RuntimeError("Failed to resolve exact CohereAsrV2 prompt_token_ids")


def _build_prompts(clips: list[dict], prompt_token_ids: list[int]) -> list[dict]:
    return [
        {
            "prompt_token_ids": prompt_token_ids,
            "multi_modal_data": {"audio": (c["wave"], 16000.0)},
        }
        for c in clips
    ]


def _read_stats(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _diff_stats(after: dict | None, before: dict | None) -> dict | None:
    if after is None:
        return None
    b = before or {}
    enc_calls = after["enc_calls"] - b.get("enc_calls", 0)
    enc_reqs = after["enc_reqs"] - b.get("enc_reqs", 0)
    vsteps = after["verify_req_steps"] - b.get("verify_req_steps", 0)
    prop = after["proposed"] - b.get("proposed", 0)
    acc = after["accepted"] - b.get("accepted", 0)
    emit = after["emitted"] - b.get("emitted", 0)
    return dict(
        enc_calls=enc_calls,
        enc_reqs=enc_reqs,
        verify_req_steps=vsteps,
        proposed=prop,
        accepted=acc,
        accept_rate=round(acc / max(1, prop), 5),
        emitted=emit,
        mean_tok_per_verify_step=round(emit / max(1, vsteps), 3),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-pkl", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-vllm")
    ap.add_argument("--use-spec", action="store_true")
    ap.add_argument("--ckpt-path", default="")
    ap.add_argument("--num-spec-tokens", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--measure-b1-clips", type=int, default=40)
    ap.add_argument("--skip-b1", action="store_true")
    args = ap.parse_args()

    with open(args.clips_pkl, "rb") as f:
        wire_clips: list[dict] = pickle.load(f)
    clips = [
        dict(
            id=c["id"],
            domain=c["domain"],
            wave=np.frombuffer(c["pcm"], dtype=np.float32).copy(),
            audio_s=c["audio_s"],
        )
        for c in wire_clips
    ]

    total_audio_s = sum(c["audio_s"] for c in clips)
    sampling_params = SamplingParams(temperature=0.0, max_tokens=448)

    stats_path = "/tmp/vllm_spec_stats.json"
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

    tag = f"spec_k{args.num_spec_tokens}_b{args.max_num_seqs}" if args.use_spec else f"baseline_b{args.max_num_seqs}"
    print(f"\n=== Initializing vLLM ({tag}, max_num_seqs={args.max_num_seqs}) ===", flush=True)
    t_init = time.perf_counter()
    llm = LLM(**kwargs)
    init_s = time.perf_counter() - t_init
    print(f"[vllm:{tag}] initialized in {init_s:.1f}s", flush=True)

    prompt_token_ids = _resolve_v2_prompt_ids(llm, args.model, clips[0]["wave"], language="en", mode="verbatim")
    prompts = _build_prompts(clips, prompt_token_ids)

    # Warmup batch path (16 clips) + B=1 path (2 clips)
    _ = llm.generate(prompts[: min(16, len(prompts))], sampling_params, use_tqdm=False)
    for w_i in range(min(2, len(prompts))):
        _ = llm.generate([prompts[w_i]], sampling_params, use_tqdm=False)
    torch.cuda.synchronize()
    st_warm = _read_stats(stats_path) if args.use_spec else None

    # 1. Full continuous-batching throughput run (all clips submitted at once to vLLM scheduler)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    torch.cuda.synchronize()
    batch_s = time.perf_counter() - t0
    st_after_batch = _read_stats(stats_path) if args.use_spec else None

    texts = [o.outputs[0].text for o in outputs]
    tok_ids = [list(o.outputs[0].token_ids) for o in outputs]
    tot_tokens = sum(len(t) for t in tok_ids)

    # 2. Single-request (B=1) real latency across diverse clips
    b1_lat_ms: list[float] = []
    b1_audio_s = 0.0
    if not args.skip_b1 and args.measure_b1_clips > 0:
        for i in range(min(args.measure_b1_clips, len(prompts))):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _ = llm.generate([prompts[i]], sampling_params, use_tqdm=False)
            torch.cuda.synchronize()
            b1_lat_ms.append((time.perf_counter() - ts) * 1e3)
            b1_audio_s += clips[i]["audio_s"]
    st_after_b1 = _read_stats(stats_path) if args.use_spec else None

    b1_sorted = sorted(b1_lat_ms)
    res = dict(
        tag=tag,
        gpu=torch.cuda.get_device_name(0),
        init_s=round(init_s, 2),
        max_num_seqs=args.max_num_seqs,
        num_spec_tokens=args.num_spec_tokens if args.use_spec else 0,
        prompt_token_ids=prompt_token_ids,
        clips=len(clips),
        audio_s=round(total_audio_s, 2),
        audio_min=round(total_audio_s / 60.0, 2),
        total_tokens=tot_tokens,
        batch_wall_s=round(batch_s, 3),
        batch_audio_s_per_s=round(total_audio_s / batch_s, 1),
        batch_tok_per_s=round(tot_tokens / batch_s, 1),
        b1_clips=len(b1_lat_ms),
        b1_min_ms=round(b1_sorted[0], 2) if b1_sorted else None,
        b1_p50_ms=round(stats.median(b1_lat_ms), 2) if b1_lat_ms else None,
        b1_p95_ms=round(b1_sorted[max(0, int(len(b1_sorted) * 0.95) - 1)], 2) if b1_sorted else None,
        b1_mean_ms=round(stats.mean(b1_lat_ms), 2) if b1_lat_ms else None,
        b1_audio_s_per_s=round(1000.0 * b1_audio_s / sum(b1_lat_ms), 1) if b1_lat_ms else None,
        batch_spec_stats=_diff_stats(st_after_batch, st_warm),
        b1_spec_stats=_diff_stats(st_after_b1, st_after_batch) if b1_lat_ms else None,
        sample_texts=texts[:5],
        texts=texts,
        tok_ids=tok_ids,
    )
    print(f"[vllm:{tag}] {json.dumps({k: v for k, v in res.items() if k not in ('tok_ids', 'texts')}, indent=2)}", flush=True)
    Path(args.out_json).write_text(json.dumps(res))

    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass


if __name__ == "__main__":
    main()
