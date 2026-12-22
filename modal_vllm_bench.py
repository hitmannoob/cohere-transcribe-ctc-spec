"""End-to-end Modal benchmark comparing BASELINE vLLM vs SPECULATIVE vLLM (`method="cohere_ctc"`)
on CohereLabs/cohere-transcribe-2.0-vllm with CUDA graphs, paged KV, and continuous batching.

Architecture note:
    `vllm/vllm-openai:cohere-asr-v2` ships its official vLLM environment in `/usr/bin/python3`
    (`/usr/local/lib/python3.12/dist-packages`), while Modal's `add_python="3.12"` provides an
    isolated Python for dataset loading (`datasets`, `soundfile`, `soxr`). We keep vLLM's
    `/usr/bin/python3` 100% dependency-clean, install ONLY our zero-dependency plugin into it,
    and run baseline vs. speculative vLLM in separate clean `/usr/bin/python3` subprocesses so
    CUDA memory and plugin hooks are completely isolated.

Examples:
    modal run modal_vllm_bench.py --gpu H100 --clips-per-domain 80 --max-num-seqs-list 128,64,32 --spec-k-list 16,12
    modal run modal_vllm_bench.py --gpu L4 --clips-per-domain 80 --max-num-seqs-list 64,32 --spec-k-list 16
"""
from __future__ import annotations

import io
import json
import os
import pickle
import random
import subprocess
from pathlib import Path
import modal

app = modal.App("cohere-2b-vllm-ctc-spec")

hf_cache = modal.Volume.from_name("cohere-transcribe-hf-cache", create_if_missing=True)
work_vol = modal.Volume.from_name("cohere-draft-head-work", create_if_missing=True)

ROOT = Path(__file__).parent

_REGISTER_PLUGIN_CMD = (
    "/usr/bin/python3 -c \""
    "import pathlib; "
    "sp = pathlib.Path('/usr/local/lib/python3.12/dist-packages'); "
    "(sp / 'vllm_cohere_ctc.pth').write_text('/app\\n'); "
    "di = sp / 'vllm_cohere_ctc-0.1.0.dist-info'; di.mkdir(exist_ok=True); "
    "(di / 'METADATA').write_text('Metadata-Version: 2.1\\nName: vllm-cohere-ctc\\nVersion: 0.1.0\\n'); "
    "(di / 'entry_points.txt').write_text('[vllm.general_plugins]\\ncohere_ctc = vllm_cohere_ctc.plugin:register\\n')\" "
    "&& /usr/bin/python3 -c \""
    "import importlib.metadata as m, vllm, vllm_cohere_ctc; "
    "eps = [e for e in m.entry_points(group='vllm.general_plugins') if e.name == 'cohere_ctc']; "
    "assert eps, 'entry point not found'; "
    "print('Verified vLLM:', vllm.__version__, 'Plugin EP:', eps[0])\""
)

vllm_image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:cohere-asr-v2",
        add_python="3.12",
    )
    .entrypoint([])
    .pip_install("datasets>=3.0.0", "soundfile", "soxr")
    .env(
        {
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "HF_HOME": "/cache/huggingface",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
    .add_local_file(ROOT / "pyproject.toml", remote_path="/app/pyproject.toml", copy=True)
    .add_local_dir(ROOT / "draft_head", remote_path="/app/draft_head", copy=True)
    .add_local_dir(ROOT / "vllm_cohere_ctc", remote_path="/app/vllm_cohere_ctc", copy=True)
    .run_commands(_REGISTER_PLUGIN_CMD)
)

VLLM_MODEL = "CohereLabs/cohere-transcribe-2.0-vllm"


def _load_diverse_clips(clips_per_domain: int) -> list[dict]:
    import soundfile as sf
    import soxr
    from datasets import Audio, load_dataset

    specs = [
        ("openslr/librispeech_asr", "clean", "test", "ls_clean", False, 1.0),
        ("openslr/librispeech_asr", "other", "test", "ls_other", False, 1.0),
        ("edinburghcstr/ami", "sdm", "test", "ami_sdm", True, 1.0),
        ("distil-whisper/earnings22", "chunked", "test", "earnings22", True, 1.0),
        ("hf-audio/esb-datasets-test-only-sorted", "gigaspeech", "test", "gigaspeech", True, 1.0),
    ]
    clips: list[dict] = []
    for repo, cfg, split, tag, streaming, min_s in specs:
        ds = load_dataset(repo, cfg, split=split, streaming=streaming)
        ds = ds.cast_column("audio", Audio(decode=False))
        got = 0
        for idx, row in enumerate(ds):
            if got >= clips_per_domain:
                break
            try:
                aud = row["audio"]
                raw = aud.get("bytes")
                w, sr = sf.read(io.BytesIO(raw), dtype="float32") if raw is not None else sf.read(aud["path"], dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=-1)
                if sr != 16000:
                    w = soxr.resample(w, sr, 16000).astype("float32")
                dur = len(w) / 16000.0
                if dur < min_s or dur > 34.5:
                    continue
                clips.append(dict(id=f"{tag}_{row.get('id', idx)}", domain=tag, wave=w, audio_s=dur))
                got += 1
            except Exception:
                continue
        print(f"[vllm-data] {tag}: {got}/{clips_per_domain} clips", flush=True)
    return clips


def _compare_pair(base_res: dict, spec_res: dict, clips: list[dict]) -> dict:
    exact_tok = sum(a == b for a, b in zip(base_res["tok_ids"], spec_res["tok_ids"]))
    exact_txt = sum(a == b for a, b in zip(base_res["texts"], spec_res["texts"]))
    mismatches = []
    for idx, (a, b) in enumerate(zip(base_res["tok_ids"], spec_res["tok_ids"])):
        if a != b:
            mismatches.append(
                dict(
                    idx=idx,
                    id=clips[idx]["id"],
                    domain=clips[idx]["domain"],
                    audio_s=round(clips[idx]["audio_s"], 2),
                    len_base=len(a),
                    len_spec=len(b),
                    base_text=base_res["texts"][idx][:160],
                    spec_text=spec_res["texts"][idx][:160],
                )
            )
    comp = dict(
        exact_token_parity=f"{exact_tok}/{len(clips)}",
        exact_token_parity_rate=round(exact_tok / len(clips), 5),
        exact_text_parity=f"{exact_txt}/{len(clips)}",
        batch_speedup=round(base_res["batch_wall_s"] / spec_res["batch_wall_s"], 3),
        baseline_batch_rt=base_res["batch_audio_s_per_s"],
        spec_batch_rt=spec_res["batch_audio_s_per_s"],
        baseline_batch_tok_s=base_res["batch_tok_per_s"],
        spec_batch_tok_s=spec_res["batch_tok_per_s"],
        batch_spec_stats=spec_res.get("batch_spec_stats"),
        sample_mismatches=mismatches[:5],
    )
    if base_res.get("b1_p50_ms") and spec_res.get("b1_p50_ms"):
        comp["b1_p50_speedup"] = round(base_res["b1_p50_ms"] / spec_res["b1_p50_ms"], 3)
        comp["b1_p95_speedup"] = round(base_res["b1_p95_ms"] / spec_res["b1_p95_ms"], 3)
        comp["b1_mean_speedup"] = round(base_res["b1_mean_ms"] / spec_res["b1_mean_ms"], 3)
        comp["b1_spec_stats"] = spec_res.get("b1_spec_stats")
    return comp


@app.function(
    image=vllm_image,
    gpu="H100",
    max_containers=2,
    volumes={"/cache/huggingface": hf_cache, "/work": work_vol},
    timeout=3600,
)
def run_vllm_sweep(
    run_id: str,
    head_name: str,
    clips_per_domain: int = 80,
    max_num_seqs_list: list[int] | None = None,
    spec_k_list: list[int] | None = None,
    measure_b1_clips: int = 40,
) -> dict:
    if max_num_seqs_list is None:
        max_num_seqs_list = [128, 64, 32]
    if spec_k_list is None:
        spec_k_list = [16, 12]

    work_vol.reload()
    ckpt_path = f"/work/ckpts/{run_id}/{head_name}/best.pt"
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Draft head checkpoint not found: {ckpt_path}")

    clips = _load_diverse_clips(clips_per_domain)
    rng = random.Random(41)
    rng.shuffle(clips)

    clips_pkl = "/tmp/vllm_bench_clips.pkl"
    wire_clips = [
        dict(id=c["id"], domain=c["domain"], pcm=c["wave"].astype("float32").tobytes(), audio_s=c["audio_s"])
        for c in clips
    ]
    with open(clips_pkl, "wb") as f:
        pickle.dump(wire_clips, f, protocol=4)

    def run_sub(use_spec: bool, max_seqs: int, k: int, run_b1: bool) -> dict:
        out_json = f"/tmp/vllm_{'spec_k'+str(k) if use_spec else 'base'}_b{max_seqs}.json"
        cmd = [
            "/usr/bin/python3",
            "/app/vllm_cohere_ctc/bench.py",
            "--clips-pkl", clips_pkl,
            "--out-json", out_json,
            "--model", VLLM_MODEL,
            "--num-spec-tokens", str(k),
            "--max-num-seqs", str(max_seqs),
            "--measure-b1-clips", str(measure_b1_clips if run_b1 else 0),
        ]
        if not run_b1:
            cmd.append("--skip-b1")
        if use_spec:
            cmd.extend(["--use-spec", "--ckpt-path", ckpt_path])
        env = os.environ.copy()
        env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        env["HF_HOME"] = "/cache/huggingface"
        env["HF_XET_HIGH_PERFORMANCE"] = "1"
        if not use_spec:
            env["VLLM_PLUGINS"] = ""
        subprocess.run(cmd, check=True, env=env)
        return json.loads(Path(out_json).read_text())

    # Sweep high batches first; measure B=1 latency on the first concurrency setting
    results_by_concurrency: dict[str, dict] = {}
    gpu_name = "unknown"

    for idx_b, max_seqs in enumerate(max_num_seqs_list):
        run_b1 = idx_b == 0
        base_res = run_sub(False, max_seqs, 0, run_b1=run_b1)
        gpu_name = base_res["gpu"]

        entry: dict = {
            "max_num_seqs": max_seqs,
            "baseline": {k: v for k, v in base_res.items() if k not in ("tok_ids", "texts")},
            "speculative": {},
            "comparisons": {},
        }
        # Only sweep all K values on the first (primary) concurrency; use primary K on remaining
        ks = spec_k_list if idx_b == 0 else [spec_k_list[0]]
        for k in ks:
            spec_res = run_sub(True, max_seqs, k, run_b1=run_b1)
            entry["speculative"][f"k{k}"] = {kk: vv for kk, vv in spec_res.items() if kk not in ("tok_ids", "texts")}
            entry["comparisons"][f"k{k}"] = _compare_pair(base_res, spec_res, clips)
        results_by_concurrency[f"B{max_seqs}"] = entry

    out = dict(
        gpu=gpu_name,
        model=VLLM_MODEL,
        head_name=head_name,
        clips=len(clips),
        audio_s=round(sum(c["audio_s"] for c in clips), 2),
        audio_min=round(sum(c["audio_s"] for c in clips) / 60.0, 2),
        max_num_seqs_list=max_num_seqs_list,
        spec_k_list=spec_k_list,
        results=results_by_concurrency,
    )
    hf_cache.commit()
    print("\n=== vLLM Final Sweep Summary ===\n", json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main(
    gpu: str = "H100",
    run_id: str = "diverse_100h_v1",
    head_name: str = "conv_2x_l4",
    clips_per_domain: int = 80,
    max_num_seqs_list: str = "128,64,32",
    spec_k_list: str = "16,12",
    measure_b1_clips: int = 40,
    smoke: bool = False,
):
    if smoke:
        clips_per_domain = 6
        max_seqs = [32]
        ks = [16]
        measure_b1_clips = 10
    else:
        max_seqs = [int(x) for x in max_num_seqs_list.split(",") if x.strip()]
        ks = [int(x) for x in spec_k_list.split(",") if x.strip()]

    fn = run_vllm_sweep.with_options(gpu=gpu)
    res = fn.remote(
        run_id=run_id,
        head_name=head_name,
        clips_per_domain=clips_per_domain,
        max_num_seqs_list=max_seqs,
        spec_k_list=ks,
        measure_b1_clips=measure_b1_clips,
    )
    out_dir = Path("results") / run_id / f"vllm_{head_name}_{gpu}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vllm_sweep.json").write_text(json.dumps(res, indent=2))
    print(f"Saved vLLM sweep to {out_dir / 'vllm_sweep.json'}")
