"""End-to-end Modal pipeline for Cohere Transcribe 2.0 CTC draft head:
  1. distill : Generate teacher greedy targets + cached block-47 hidden states on max 2 parallel H100s
               Supports both single-dataset LibriSpeech and a 7-domain 100%-real-human diverse mix
               (AMI far-field/close-mic meetings, People's Speech dirty/clean, VoxPopuli accented,
               LibriSpeech clean+other, plus real OpenSLR SLR28 noise/reverb/8kHz telephony).
  2. train   : Train linear/conv/conv_2x_l4 CTC heads on H100 from cached features
  3. eval    : Benchmark real online speculative decoding (KV rollback + bidirectional aligner)
               on L4 / H100 / RTX-PRO-6000 across clean, noisy, meetings, earnings calls, & podcasts.
"""
from __future__ import annotations

import io
import json
import random
from pathlib import Path
import modal

app = modal.App("cohere-2b-draft-pipeline")

hf_cache = modal.Volume.from_name("cohere-transcribe-hf-cache", create_if_missing=True)
work_vol = modal.Volume.from_name("cohere-draft-head-work", create_if_missing=True)

ROOT = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1", "ffmpeg", "unzip")
    .pip_install(
        "transformers[torch,audio]>=5.27.0,<6",
        "datasets>=3.0.0",
        "soundfile",
        "numpy",
        "pyarrow",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/huggingface",
            "PYTHONPATH": "/app",
        }
    )
    .add_local_dir(ROOT / "draft_head", remote_path="/app/draft_head")
)

HEAD_PRESETS = {
    "linear_1x": dict(arch="linear", upsample=1, lr=3e-3, dropout=0.0),
    "linear_2x": dict(arch="linear", upsample=2, lr=2e-3, dropout=0.0),
    "conv_1x": dict(arch="conv", upsample=1, hidden_dim=512, num_conv_blocks=2, kernel_size=5, lr=1.5e-3, dropout=0.1),
    "conv_2x": dict(arch="conv", upsample=2, hidden_dim=512, num_conv_blocks=2, kernel_size=5, lr=1.5e-3, dropout=0.1),
    "conv_2x_l4": dict(arch="conv", upsample=2, hidden_dim=768, num_conv_blocks=4, kernel_size=7, lr=1e-3, dropout=0.1),
    "conformer_2x": dict(arch="conformer", upsample=2, hidden_dim=768, num_conv_blocks=4, num_heads=12, kernel_size=7, lr=8e-4, dropout=0.1),
}

OPENSLR_RIRS_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"


def _decode_audio_row(row: dict):
    import soundfile as sf

    aud = row["audio"]
    raw_bytes = aud.get("bytes")
    if raw_bytes is None and aud.get("path"):
        return sf.read(aud["path"], dtype="float32")
    return sf.read(io.BytesIO(raw_bytes), dtype="float32")


def _iter_hf_source(
    repo: str,
    config: str | None,
    split: str,
    max_valid: int,
    tag: str,
    start_skip: int = 0,
    streaming: bool = True,
    min_s: float = 0.4,
    max_s: float = 34.5,
    augment_prob: float = 0.0,
    augmenter=None,
    seed: int = 41,
):
    """Stream any Hugging Face audio dataset cleanly without downloading unused splits."""
    from datasets import Audio, load_dataset
    from draft_head.distill import resample_to_16k_mono

    rng = random.Random(seed)
    ds = (
        load_dataset(repo, config, split=split, streaming=streaming)
        if config
        else load_dataset(repo, split=split, streaming=streaming)
    )
    ds = ds.cast_column("audio", Audio(decode=False))

    yielded = 0
    seen = 0
    for idx, row in enumerate(ds):
        if idx < start_skip:
            continue
        if yielded >= max_valid:
            break
        seen += 1
        try:
            wave, sr = _decode_audio_row(row)
            wave = resample_to_16k_mono(wave, int(sr))
        except Exception:
            continue
        dur = len(wave) / 16000.0
        if dur < min_s or dur > max_s:
            continue
        aug_tag = ""
        if augment_prob > 0.0 and augmenter is not None and rng.random() < augment_prob:
            wave, aug_name = augmenter.augment(wave)
            aug_tag = f"_aug_{aug_name}"
        raw_id = row.get("id") or row.get("audio_id") or row.get("segment_id") or idx
        ref_text = row.get("text") or row.get("transcription") or row.get("raw_text") or ""
        yielded += 1
        yield dict(
            id=f"{tag}_{raw_id}{aug_tag}",
            domain=tag,
            audio=wave,
            sampling_rate=16000,
            ref_text=str(ref_text),
        )
    print(f"[source:{tag}] yielded {yielded}/{max_valid} valid clips (scanned {seen})", flush=True)


def _iter_source_specs(specs: list[dict], augmenter=None):
    for i, sp in enumerate(specs):
        try:
            yield from _iter_hf_source(
                repo=sp["repo"],
                config=sp.get("config"),
                split=sp["split"],
                max_valid=sp["count"],
                tag=sp["tag"],
                start_skip=sp.get("start_skip", 0),
                streaming=sp.get("streaming", True),
                min_s=sp.get("min_s", 0.4),
                max_s=sp.get("max_s", 34.5),
                augment_prob=sp.get("augment_prob", 0.0),
                augmenter=augmenter,
                seed=41 + i,
            )
        except Exception as e:
            print(f"[source:{sp.get('tag')}] SKIPPED due to {type(e).__name__}: {e}", flush=True)


@app.function(
    image=image,
    cpu=4,
    volumes={"/cache/huggingface": hf_cache, "/work": work_vol},
    timeout=300,
)
def prepare_noise_bank(max_esc50: int = 500, max_musan: int = 300) -> dict:
    """Cache real environmental & MUSAN noise clips as fast 16 kHz WAVs on work_vol (~15s)."""
    import soundfile as sf
    from datasets import Audio, load_dataset
    from draft_head.distill import resample_to_16k_mono

    dest = Path("/work/noise_bank")
    dest.mkdir(parents=True, exist_ok=True)
    existing = list(dest.glob("*.wav"))
    if len(existing) >= 400:
        print(f"[noise-bank] Already cached ({len(existing)} WAVs)", flush=True)
        return dict(cached=True, total_wavs=len(existing))

    saved = 0
    for tag, repo, split, limit in [
        ("esc50", "ashraq/esc50", "train", max_esc50),
        ("musan", "FluidInference/musan", "train", max_musan),
    ]:
        try:
            ds = load_dataset(repo, split=split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            n = 0
            for idx, row in enumerate(ds):
                if n >= limit:
                    break
                try:
                    w, sr = _decode_audio_row(row)
                    w = resample_to_16k_mono(w, int(sr))
                    if len(w) < 8000:
                        continue
                    w = w[: 16000 * 15]  # cap each noise file at 15s
                    sf.write(str(dest / f"{tag}_{idx:05d}.wav"), w, 16000)
                    n += 1
                    saved += 1
                except Exception:
                    continue
            print(f"[noise-bank] Saved {n} real noise clips from {repo}", flush=True)
        except Exception as e:
            print(f"[noise-bank] Skipping {repo}: {type(e).__name__}: {e}", flush=True)

    work_vol.commit()
    total = len(list(dest.glob("*.wav")))
    return dict(cached=False, saved_new=saved, total_wavs=total)


@app.function(
    image=image,
    gpu="H100",
    max_containers=2,  # Hard limit: never exceed 2 parallel H100s
    volumes={"/cache/huggingface": hf_cache, "/work": work_vol},
    timeout=3600,
)
def run_distill_worker(
    run_id: str,
    target_split: str,
    source_specs: list[dict],
    shard_prefix: str,
    batch_size: int = 40,
    use_openslr_aug: bool = True,
    language: str = "en",
    mode: str = "verbatim",
) -> dict:
    from draft_head.augment import RealNoiseAugmenter
    from draft_head.distill import distill_examples

    work_vol.reload()
    augmenter = RealNoiseAugmenter(Path("/work/noise_bank"), seed=hash(shard_prefix) & 0xFFFF) if use_openslr_aug else None
    base = Path("/work/data") / run_id / target_split
    total_target = sum(sp["count"] for sp in source_specs)
    print(
        f"[modal-worker:{shard_prefix}] {len(source_specs)} sources ({total_target} target clips) -> {base}",
        flush=True,
    )
    summary = distill_examples(
        _iter_source_specs(source_specs, augmenter=augmenter),
        out_dir=base,
        language=language,
        mode=mode,
        batch_size=batch_size,
        shard_prefix=shard_prefix,
        save_features=True,
        max_examples=total_target,
    )
    work_vol.commit()
    hf_cache.commit()
    return summary


@app.function(
    image=image,
    gpu="H100",
    max_containers=2,
    memory=65536,
    volumes={"/cache/huggingface": hf_cache, "/work": work_vol},
    timeout=3600,
)
def run_train(
    run_id: str,
    head_names: list[str],
    epochs: int = 15,
    batch_size: int = 64,
) -> dict:
    from draft_head.heads import DraftHeadConfig
    from draft_head.train import train_draft_head

    work_vol.reload()
    data_base = Path("/work/data") / run_id
    ckpt_base = Path("/work/ckpts") / run_id
    results = {}

    for name in head_names:
        if name not in HEAD_PRESETS:
            raise ValueError(f"Unknown head preset '{name}'. Available: {list(HEAD_PRESETS)}")
        preset = dict(HEAD_PRESETS[name])
        lr = preset.pop("lr")
        cfg = DraftHeadConfig(**preset)
        print(f"\n=== Training {name} ({cfg}) ===", flush=True)
        summary = train_draft_head(
            train_dir=data_base / "train",
            val_dir=data_base / "val",
            out_dir=ckpt_base / name,
            cfg=cfg,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        )
        results[name] = summary
        work_vol.commit()

    return results


@app.function(
    image=image,
    gpu="L4",
    volumes={"/cache/huggingface": hf_cache, "/work": work_vol},
    timeout=3600,
)
def run_eval(
    run_id: str,
    head_name: str,
    eval_suite: str = "diverse",
    windows: list[int] = (4, 8, 12, 16),
    batches: list[int] = (1, 8, 16, 32),
    timing_clips: int = 4,
    warmup: int = 2,
    repeats: int = 8,
    language: str = "en",
    mode: str = "verbatim",
) -> dict[str, str]:
    import torch
    from draft_head.eval_bench import evaluate_speculative_end_to_end

    work_vol.reload()
    ckpt_path = Path("/work/ckpts") / run_id / head_name / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if eval_suite == "diverse":
        # 125 unseen real-world clips across 5 domains (25 each):
        # clean read, noisy read, far-field conference meetings, phone earnings calls (numbers/names), YouTube/podcasts!
        eval_specs = [
            dict(repo="openslr/librispeech_asr", config="clean", split="test", count=25, tag="ls_clean", streaming=False),
            dict(repo="openslr/librispeech_asr", config="other", split="test", count=25, tag="ls_other", streaming=False),
            dict(repo="edinburghcstr/ami", config="sdm", split="test", count=25, tag="ami_sdm", min_s=2.0, streaming=True),
            dict(repo="distil-whisper/earnings22", config="chunked", split="test", count=25, tag="earnings22", min_s=2.0, streaming=True),
            dict(repo="hf-audio/esb-datasets-test-only-sorted", config="gigaspeech", split="test", count=25, tag="gigaspeech", min_s=2.0, streaming=True),
        ]
    else:
        eval_specs = [
            dict(repo="openslr/librispeech_asr", config="clean", split="test", count=50, tag="clean_test", streaming=False),
            dict(repo="openslr/librispeech_asr", config="other", split="test", count=50, tag="other_test", streaming=False),
        ]

    total_clips = sum(s["count"] for s in eval_specs)
    gpu_tag = torch.cuda.get_device_name(0).replace(" ", "_").replace("/", "_")
    out_dir = Path("/work/evals") / run_id / f"{head_name}_{eval_suite}_{gpu_tag}"

    evaluate_speculative_end_to_end(
        head_ckpt=ckpt_path,
        examples=_iter_source_specs(eval_specs),
        out_dir=out_dir,
        language=language,
        mode=mode,
        windows=list(windows),
        batches=list(batches),
        max_quality_clips=total_clips,
        timing_clips=timing_clips,
        warmup=warmup,
        repeats=repeats,
    )
    work_vol.commit()

    files = {}
    for fname in ("eval_summary.json", "batch_latency.csv", "quality_clips.jsonl"):
        p = out_dir / fname
        if p.exists():
            files[fname] = p.read_text()
    return files


@app.function(
    image=image,
    gpu="H100",
    max_containers=2,  # Hard cap: never exceed 2 parallel H100s
    volumes={"/cache/huggingface": hf_cache, "/work": work_vol},
    timeout=7200,
)
def run_bench100h_worker(
    run_id: str,
    head_name: str,
    source_specs: list[dict],
    worker_tag: str,
    batch_size: int = 32,
    window: int = 16,
) -> dict:
    from draft_head.bench_100h import benchmark_heterogeneous_stream

    work_vol.reload()
    ckpt_path = Path("/work/ckpts") / run_id / head_name / "best.pt"
    out_dir = Path("/work/evals") / run_id / f"bench100h_{head_name}"
    total_target = sum(sp["count"] for sp in source_specs)
    res = benchmark_heterogeneous_stream(
        head_ckpt=ckpt_path,
        examples=_iter_source_specs(source_specs),
        out_dir=out_dir,
        worker_tag=worker_tag,
        batch_size=batch_size,
        window=window,
        max_examples=total_target,
    )
    work_vol.commit()
    return res


@app.function(
    image=image,
    gpu="H100",
    max_containers=2,
    volumes={"/cache/huggingface": hf_cache, "/work": work_vol},
    timeout=3600,
)
def run_bench50_batches(
    run_id: str,
    head_name: str,
    batches: list[int] = (32, 16, 8, 4, 1),
    window: int = 16,
    warmup: int = 1,
    repeats: int = 3,
) -> dict[str, str]:
    from draft_head.bench_100h import benchmark_50clip_batches

    work_vol.reload()
    ckpt_path = Path("/work/ckpts") / run_id / head_name / "best.pt"
    out_dir = Path("/work/evals") / run_id / f"bench50_batches_{head_name}_H100"

    specs = [
        dict(repo="openslr/librispeech_asr", config="clean", split="test", count=10, tag="ls_clean", streaming=False),
        dict(repo="openslr/librispeech_asr", config="other", split="test", count=10, tag="ls_other", streaming=False),
        dict(repo="edinburghcstr/ami", config="sdm", split="test", count=10, tag="ami_sdm", min_s=2.0, streaming=True),
        dict(repo="distil-whisper/earnings22", config="chunked", split="test", count=10, tag="earnings22", min_s=2.0, streaming=True),
        dict(repo="hf-audio/esb-datasets-test-only-sorted", config="gigaspeech", split="test", count=10, tag="gigaspeech", min_s=2.0, streaming=True),
    ]
    benchmark_50clip_batches(
        head_ckpt=ckpt_path,
        examples=_iter_source_specs(specs),
        out_dir=out_dir,
        batches=list(batches),
        window=window,
        warmup=warmup,
        repeats=repeats,
    )
    work_vol.commit()
    files = {}
    for fname in ("batch_50clips_summary.json", "batch_50clips.csv"):
        p = out_dir / fname
        if p.exists():
            files[fname] = p.read_text()
    return files


@app.function(
    image=image,
    gpu="H100",
    max_containers=2,
    volumes={"/cache/huggingface": hf_cache, "/work": work_vol},
    timeout=3600,
)
def run_bench_continuous(
    run_id: str,
    head_name: str,
    clips_per_domain: int = 80,
    batches: list[int] = (32, 16, 8, 4, 1),
    window: int = 16,
) -> dict[str, str]:
    import torch
    from draft_head.continuous_batch import benchmark_continuous_batching

    work_vol.reload()
    ckpt_path = Path("/work/ckpts") / run_id / head_name / "best.pt"
    gpu_tag = torch.cuda.get_device_name(0).replace(" ", "_").replace("/", "_")
    out_dir = Path("/work/evals") / run_id / f"continuous_{head_name}_{gpu_tag}"

    specs = [
        dict(repo="openslr/librispeech_asr", config="clean", split="test", count=clips_per_domain, tag="ls_clean", streaming=False),
        dict(repo="openslr/librispeech_asr", config="other", split="test", count=clips_per_domain, tag="ls_other", streaming=False),
        dict(repo="edinburghcstr/ami", config="sdm", split="test", count=clips_per_domain, tag="ami_sdm", min_s=1.0, streaming=True),
        dict(repo="distil-whisper/earnings22", config="chunked", split="test", count=clips_per_domain, tag="earnings22", min_s=1.0, streaming=True),
        dict(repo="hf-audio/esb-datasets-test-only-sorted", config="gigaspeech", split="test", count=clips_per_domain, tag="gigaspeech", min_s=1.0, streaming=True),
    ]
    benchmark_continuous_batching(
        head_ckpt=ckpt_path,
        examples=_iter_source_specs(specs),
        out_dir=out_dir,
        batches=list(batches),
        window=window,
    )
    work_vol.commit()
    p = out_dir / "continuous_batch_summary.json"
    return {"continuous_batch_summary.json": p.read_text()} if p.exists() else {}


def _parse_ints(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


@app.local_entrypoint()
def main(
    stage: str = "distill_diverse",
    run_id: str = "diverse_100h_v1",
    gpu: str = "L4",
    distill_batch: int = 40,
    heads_spec: str = "conv_2x,conv_2x_l4",
    epochs: int = 15,
    train_batch: int = 64,
    head_name: str = "conv_2x_l4",
    eval_suite: str = "diverse",
    windows: str = "4,8,12,16",
    batches: str = "1,8,16,32",
    timing_clips: int = 4,
    warmup: int = 2,
    repeats: int = 8,
    output: str = "",
):
    out_base = Path(output) if output else Path("results") / run_id
    out_base.mkdir(parents=True, exist_ok=True)

    if stage == "distill_diverse":
        # Step 1: Cache real environmental (ESC-50) + MUSAN noise clips on volume (~15s on CPU)
        noise_info = prepare_noise_bank.remote()
        print("Real noise bank status:", noise_info, flush=True)

        # Step 2: Launch EXACTLY 2 parallel H100 workers covering 7 real-human speech domains + real noise/RIR/telephony!
        # Worker 0 (~16,000 clips): noisy far-field meetings + close-mic meetings + dirty web/podcasts + clean+noise-aug
        worker0_specs = [
            dict(repo="edinburghcstr/ami", config="sdm", split="train", count=5000, tag="ami_sdm", min_s=0.6, streaming=True),
            dict(repo="edinburghcstr/ami", config="ihm", split="train", count=3000, tag="ami_ihm", start_skip=15000, min_s=0.6, streaming=True),
            dict(repo="MLCommons/peoples_speech", config="dirty", split="train", count=6000, tag="ps_dirty", min_s=1.0, streaming=True),
            dict(repo="openslr/librispeech_asr", config="clean", split="train.100", count=2000, tag="ls_clean_aug", streaming=False, augment_prob=0.85),
        ]
        # Worker 1 (~16,000 clips): real-world podcasts/lectures + accented EU Parliament + noisy audiobooks + clean audiobooks
        worker1_specs = [
            dict(repo="MLCommons/peoples_speech", config="clean", split="train", count=4000, tag="ps_clean", min_s=1.0, streaming=True, augment_prob=0.20),
            dict(repo="facebook/voxpopuli", config="en", split="train", count=5000, tag="voxpopuli_en", min_s=1.0, streaming=True, augment_prob=0.30),
            dict(repo="openslr/librispeech_asr", config="other", split="train.500", count=5000, tag="ls_other", streaming=False, augment_prob=0.25),
            dict(repo="openslr/librispeech_asr", config="clean", split="train.100", count=2000, tag="ls_clean", start_skip=2000, streaming=False, augment_prob=0.0),
        ]
        # Multi-domain validation (~800 clips): clean + other + noisy meetings + accented speeches
        val_specs = [
            dict(repo="openslr/librispeech_asr", config="clean", split="validation", count=200, tag="val_ls_clean", streaming=False),
            dict(repo="openslr/librispeech_asr", config="other", split="validation", count=200, tag="val_ls_other", streaming=False),
            dict(repo="edinburghcstr/ami", config="sdm", split="validation", count=200, tag="val_ami_sdm", min_s=1.0, streaming=True),
            dict(repo="facebook/voxpopuli", config="en", split="validation", count=200, tag="val_voxpopuli", min_s=1.0, streaming=True),
        ]

        print("Launching 2 parallel H100 distillation workers (~32,000 diverse real-human clips)...", flush=True)
        train_jobs = [
            (run_id, "train", worker0_specs, "diverse_w0", distill_batch, True),
            (run_id, "train", worker1_specs, "diverse_w1", distill_batch, True),
        ]
        train_results = list(run_distill_worker.starmap(train_jobs))

        print("Distilling multi-domain validation set (800 clips) on 1 H100...", flush=True)
        val_res = run_distill_worker.remote(run_id, "val", val_specs, "diverse_val", distill_batch, False)

        res = dict(run_id=run_id, noise_bank=noise_info, train_workers=train_results, val=val_res)
        (out_base / "distill_summary.json").write_text(json.dumps(res, indent=2))
        print(f"Saved distill summary to {out_base / 'distill_summary.json'}")
    elif stage == "train":
        names = [x.strip() for x in heads_spec.split(",") if x.strip()]
        res = run_train.remote(
            run_id=run_id,
            head_names=names,
            epochs=epochs,
            batch_size=train_batch,
        )
        (out_base / "train_results.json").write_text(json.dumps(res, indent=2))
        print(f"Saved train results to {out_base / 'train_results.json'}")
    elif stage == "eval":
        fn = run_eval.with_options(gpu=gpu)
        files = fn.remote(
            run_id=run_id,
            head_name=head_name,
            eval_suite=eval_suite,
            windows=_parse_ints(windows),
            batches=_parse_ints(batches),
            timing_clips=timing_clips,
            warmup=warmup,
            repeats=repeats,
        )
        eval_dir = out_base / f"eval_{head_name}_{eval_suite}_{gpu}"
        eval_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in files.items():
            (eval_dir / fname).write_text(content)
        print(f"Saved eval files to {eval_dir}: {', '.join(sorted(files))}")
    elif stage == "bench100h_smoke":
        smoke_specs = [
            dict(repo="openslr/librispeech_asr", config="clean", split="test", count=32, tag="ls_clean", streaming=False),
            dict(repo="distil-whisper/earnings22", config="chunked", split="test", count=32, tag="earnings22", min_s=2.0, streaming=True),
        ]
        res = run_bench100h_worker.remote(run_id, head_name, smoke_specs, "smoke_b32", 32, 16)
        (out_base / "bench100h_smoke.json").write_text(json.dumps(res, indent=2))
        print("Smoke result:", json.dumps(res["overall"], indent=2))
    elif stage == "bench100h":
        # ~105 hours (~34,000+ clips) 100% unseen real-human speech across 7 domains on 2 parallel H100s at B=32!
        w0_specs = [
            dict(repo="openslr/librispeech_asr", config="clean", split="test", count=2620, tag="ls_clean_test", streaming=False),
            dict(repo="openslr/librispeech_asr", config="clean", split="train.360", count=10000, tag="ls_clean_360", streaming=True),
            dict(repo="edinburghcstr/ami", config="sdm", split="test", count=3500, tag="ami_sdm_test", min_s=0.6, streaming=True),
            dict(repo="distil-whisper/earnings22", config="chunked", split="test", count=2000, tag="earnings22", min_s=1.0, streaming=True),
            dict(repo="hf-audio/esb-datasets-test-only-sorted", config="gigaspeech", split="test", count=1500, tag="gigaspeech", min_s=1.0, streaming=True),
        ]
        w1_specs = [
            dict(repo="openslr/librispeech_asr", config="other", split="test", count=2939, tag="ls_other_test", streaming=False),
            dict(repo="openslr/librispeech_asr", config="other", split="train.500", count=6000, tag="ls_other_500", start_skip=10000, streaming=False),
            dict(repo="MLCommons/peoples_speech", config="dirty", split="train", count=5000, tag="ps_dirty", start_skip=15000, min_s=1.0, streaming=True),
            dict(repo="facebook/voxpopuli", config="en", split="train", count=4000, tag="voxpopuli_en", start_skip=15000, min_s=1.0, streaming=True),
        ]
        print("Launching 2 parallel H100 workers for 100h+ heterogeneous B=32 benchmark...", flush=True)
        w_res = list(
            run_bench100h_worker.starmap(
                [
                    (run_id, head_name, w0_specs, "w0", 32, 16),
                    (run_id, head_name, w1_specs, "w1", 32, 16),
                ]
            )
        )
        # Merge raw counts across both H100 workers
        keys = [
            "clips", "exact_clips", "audio_s", "tokens", "passes", "proposed", "accepted",
            "rejections", "fmt_rejections", "rollbacks", "enc_ms", "d0_dec_ms", "spec_dec_ms",
        ]
        merged_raw = {k: sum(r["raw_counts"][k] for r in w_res) for k in keys}
        by_dom_raw: dict[str, dict] = {}
        for r in w_res:
            for d, vals in r["by_domain_raw"].items():
                if d not in by_dom_raw:
                    by_dom_raw[d] = {k: 0 for k in keys}
                for k in keys:
                    by_dom_raw[d][k] += vals[k]

        def fin(a: dict) -> dict:
            d0f = a["enc_ms"] + a["d0_dec_ms"]
            spf = a["enc_ms"] + a["spec_dec_ms"]
            return dict(
                clips=a["clips"],
                exact_clips=a["exact_clips"],
                exact_parity_rate=round(a["exact_clips"] / max(1, a["clips"]), 6),
                audio_hours=round(a["audio_s"] / 3600.0, 3),
                mean_tokens_per_pass=round(a["tokens"] / max(1, a["passes"]), 3),
                mean_accepted_prefix=round(a["accepted"] / max(1, a["passes"]), 3),
                acceptance_rate=round(a["accepted"] / max(1, a["proposed"]), 4),
                formatting_rejection_share=round(a["fmt_rejections"] / max(1, a["rejections"]), 4),
                dec_speedup=round(a["d0_dec_ms"] / max(1e-6, a["spec_dec_ms"]), 4),
                full_speedup=round(d0f / max(1e-6, spf), 4),
                d0_audio_s_per_s=round(1000.0 * a["audio_s"] / max(1e-6, d0f), 1),
                spec_audio_s_per_s=round(1000.0 * a["audio_s"] / max(1e-6, spf), 1),
            )

        merged = dict(
            run_id=run_id,
            head_name=head_name,
            batch_size=32,
            window=16,
            overall=fin(merged_raw),
            by_domain={d: fin(v) for d, v in sorted(by_dom_raw.items())},
            workers=[dict(worker=r["worker"], elapsed_s=r["elapsed_s"], overall=r["overall"]) for r in w_res],
            mismatches=[m for r in w_res for m in r["mismatch_samples"]],
        )
        out_path = out_base / f"bench100h_{head_name}_H100.json"
        out_path.write_text(json.dumps(merged, indent=2))
        print(f"Saved merged 100h report to {out_path}:\n", json.dumps(merged["overall"], indent=2))
    elif stage == "bench50_batches":
        files = run_bench50_batches.remote(
            run_id=run_id,
            head_name=head_name,
            batches=_parse_ints(batches),
            window=16,
            warmup=1,
            repeats=3,
        )
        b_dir = out_base / f"bench50_batches_{head_name}_H100"
        b_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in files.items():
            (b_dir / fname).write_text(content)
        print(f"Saved 50-clip batch sweep to {b_dir}: {', '.join(sorted(files))}")
    elif stage == "bench_continuous":
        fn = run_bench_continuous.with_options(gpu=gpu)
        files = fn.remote(
            run_id=run_id,
            head_name=head_name,
            clips_per_domain=80,  # 400 diverse clips (~1 hour of audio) across all 5 domains!
            batches=_parse_ints(batches),
            window=16,
        )
        c_dir = out_base / f"continuous_{head_name}_{gpu}"
        c_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in files.items():
            (c_dir / fname).write_text(content)
        print(f"Saved continuous batching results to {c_dir}: {', '.join(sorted(files))}")
    else:
        raise SystemExit(f"Unknown --stage '{stage}'.")
