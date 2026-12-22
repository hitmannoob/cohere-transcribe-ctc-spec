"""Formal 5-domain WER & ΔWER verification for Baseline vLLM vs Speculative vLLM (`method="cohere_ctc"`).

Evaluates standard Open ASR Leaderboard EnglishTextNormalizer WER (plus hyp-vs-hyp WER and exact
token / normalized-text parity) across:
  - LibriSpeech test-clean (full 2,620 clips)
  - LibriSpeech test-other (full 2,939 clips)
  - AMI SDM test (up to 1,000 clips)
  - Earnings-22 chunked test (up to 1,000 clips)
  - GigaSpeech test (up to 1,000 clips)

Example:
    modal run modal_vllm_wer.py --gpu H100 --num-spec-tokens 16 --max-num-seqs 128
"""
from __future__ import annotations

import io
import json
import os
import pickle
import re
import subprocess
from pathlib import Path
import modal

app = modal.App("cohere-2b-vllm-wer-eval")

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

wer_image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:cohere-asr-v2",
        add_python="3.12",
    )
    .entrypoint([])
    .pip_install("datasets>=3.0.0", "soundfile", "soxr", "jiwer>=3.0.0", "whisper-normalizer")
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

# GigaSpeech special punctuation tags present in HF esb-datasets reference text
_GIGA_TAGS = {
    "<COMMA>": ",",
    "<PERIOD>": ".",
    "<QUESTIONMARK>": "?",
    "<EXCLAMATIONPOINT>": "!",
}
_ANGLE_TAG_RE = re.compile(r"<[^>]+>")


def _extract_ref(row: dict, domain: str) -> str:
    txt = row.get("text")
    if not txt:
        txt = row.get("transcription") or row.get("sentence") or ""
    txt = str(txt).strip()
    if domain == "gigaspeech":
        for k, v in _GIGA_TAGS.items():
            txt = txt.replace(k, v)
        txt = _ANGLE_TAG_RE.sub(" ", txt)
    return txt.strip()


def _prepare_domain_pkls(
    ls_max: int,
    stream_max: int,
    out_dir: Path,
) -> tuple[list[dict], dict[str, list[dict]]]:
    import soundfile as sf
    import soxr
    from datasets import Audio, load_dataset

    specs = [
        ("openslr/librispeech_asr", "clean", "test", "ls_clean", False, ls_max),
        ("openslr/librispeech_asr", "other", "test", "ls_other", False, ls_max),
        ("edinburghcstr/ami", "sdm", "test", "ami_sdm", True, stream_max),
        ("distil-whisper/earnings22", "chunked", "test", "earnings22", True, stream_max),
        ("hf-audio/esb-datasets-test-only-sorted", "gigaspeech", "test", "gigaspeech", True, stream_max),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    meta_by_dom: dict[str, list[dict]] = {}

    for repo, cfg, split, dom, streaming, max_clips in specs:
        ds = load_dataset(repo, cfg, split=split, streaming=streaming)
        ds = ds.cast_column("audio", Audio(decode=False))
        wire_clips: list[dict] = []
        metas: list[dict] = []
        for idx, row in enumerate(ds):
            if max_clips > 0 and len(wire_clips) >= max_clips:
                break
            ref = _extract_ref(row, dom)
            if not ref or ref.lower() in ("ignore_time_segment_in_scoring",):
                continue
            try:
                aud = row["audio"]
                raw = aud.get("bytes")
                w, sr = (
                    sf.read(io.BytesIO(raw), dtype="float32")
                    if raw is not None
                    else sf.read(aud["path"], dtype="float32")
                )
                if w.ndim > 1:
                    w = w.mean(axis=-1)
                if sr != 16000:
                    w = soxr.resample(w, sr, 16000).astype("float32")
                dur = len(w) / 16000.0
                if dur < 0.5 or dur > 34.5:
                    continue
                cid = f"{dom}_{row.get('id', idx)}"
                wire_clips.append(
                    dict(id=cid, domain=dom, pcm=w.astype("float32").tobytes(), audio_s=dur, ref=ref)
                )
                metas.append(dict(id=cid, domain=dom, audio_s=dur, ref=ref))
            except Exception:
                continue

        pkl_path = out_dir / f"{dom}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(wire_clips, f, protocol=4)
        tot_min = sum(m["audio_s"] for m in metas) / 60.0
        print(f"[wer-data] {dom}: {len(metas)} clips ({tot_min:.1f} min) -> {pkl_path}", flush=True)
        manifest.append(dict(domain=dom, pkl_path=str(pkl_path)))
        meta_by_dom[dom] = metas

    return manifest, meta_by_dom


def _compute_wer_metrics(
    refs: list[str],
    base_hyps: list[str],
    spec_hyps: list[str],
    base_ids: list[list[int]],
    spec_ids: list[list[int]],
    metas: list[dict],
) -> tuple[dict, list[tuple[str, str, str]]]:
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer

    normalizer = EnglishTextNormalizer()

    # Keep pairs whose normalized reference is non-empty (standard Open ASR Leaderboard rule)
    norm_refs: list[str] = []
    norm_base: list[str] = []
    norm_spec: list[str] = []
    triples: list[tuple[str, str, str]] = []
    diffs: list[dict] = []

    exact_tok = 0
    exact_raw = 0
    exact_norm = 0

    for i, (r, bh, sh, bi, si) in enumerate(zip(refs, base_hyps, spec_hyps, base_ids, spec_ids)):
        if bi == si:
            exact_tok += 1
        if bh == sh:
            exact_raw += 1
        nr = normalizer(r).strip()
        nb = normalizer(bh).strip()
        ns = normalizer(sh).strip()
        if nb == ns:
            exact_norm += 1
        elif len(diffs) < 5:
            diffs.append(
                dict(
                    id=metas[i]["id"],
                    audio_s=round(metas[i]["audio_s"], 2),
                    ref=nr[:140],
                    base=nb[:140],
                    spec=ns[:140],
                )
            )
        if nr:
            norm_refs.append(nr)
            norm_base.append(nb)
            norm_spec.append(ns)
            triples.append((nr, nb, ns))

    base_out = jiwer.process_words(norm_refs, norm_base)
    spec_out = jiwer.process_words(norm_refs, norm_spec)

    # Direct hyp-vs-hyp divergence (only over pairs with non-empty normalized baseline)
    nonempty_b = [(nb, ns) for nb, ns in zip(norm_base, norm_spec) if nb]
    hyp_wer = (
        jiwer.wer([x[0] for x in nonempty_b], [x[1] for x in nonempty_b]) * 100.0
        if nonempty_b
        else 0.0
    )

    n = len(refs)
    base_wer_pct = base_out.wer * 100.0
    spec_wer_pct = spec_out.wer * 100.0
    delta_wer_pp = spec_wer_pct - base_wer_pct

    metrics = dict(
        clips_total=n,
        clips_scored_wer=len(norm_refs),
        ref_words=int(base_out.hits + base_out.substitutions + base_out.deletions),
        baseline_wer_pct=round(base_wer_pct, 4),
        spec_wer_pct=round(spec_wer_pct, 4),
        delta_wer_pp=round(delta_wer_pp, 4),
        spec_vs_base_wer_pct=round(hyp_wer, 4),
        exact_token_parity=f"{exact_tok}/{n}",
        exact_token_parity_pct=round(100.0 * exact_tok / max(1, n), 3),
        exact_raw_text_parity_pct=round(100.0 * exact_raw / max(1, n), 3),
        exact_norm_text_parity=f"{exact_norm}/{n}",
        exact_norm_text_parity_pct=round(100.0 * exact_norm / max(1, n), 3),
        sample_norm_diffs=diffs,
    )
    return metrics, triples


@app.function(
    image=wer_image,
    gpu="H100",
    max_containers=2,
    volumes={"/cache/huggingface": hf_cache, "/work": work_vol},
    timeout=3600,
)
def run_vllm_wer_eval(
    run_id: str,
    head_name: str,
    num_spec_tokens: int = 16,
    max_num_seqs: int = 128,
    ls_max: int = 0,
    stream_max: int = 1000,
) -> dict:
    import jiwer

    work_vol.reload()
    ckpt_path = f"/work/ckpts/{run_id}/{head_name}/best.pt"
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Draft head checkpoint not found: {ckpt_path}")

    data_dir = Path("/tmp/wer_pkls")
    manifest, meta_by_dom = _prepare_domain_pkls(ls_max=ls_max, stream_max=stream_max, out_dir=data_dir)
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    def run_sub(use_spec: bool) -> dict:
        out_json = f"/tmp/vllm_wer_{'spec' if use_spec else 'base'}.json"
        cmd = [
            "/usr/bin/python3",
            "/app/vllm_cohere_ctc/wer_bench.py",
            "--manifest-json", str(manifest_path),
            "--out-json", out_json,
            "--model", VLLM_MODEL,
            "--num-spec-tokens", str(num_spec_tokens),
            "--max-num-seqs", str(max_num_seqs),
        ]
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

    base_out = run_sub(False)
    spec_out = run_sub(True)

    per_domain_report: dict[str, dict] = {}
    all_triples: list[tuple[str, str, str]] = []
    tot_clips = 0
    tot_audio_s = 0.0
    tot_base_wall = 0.0
    tot_spec_wall = 0.0
    tot_exact_tok = 0
    tot_exact_norm = 0
    tot_vsteps = 0
    tot_emitted = 0
    tot_proposed = 0
    tot_accepted = 0

    for entry in manifest:
        dom = entry["domain"]
        metas = meta_by_dom[dom]
        refs = [m["ref"] for m in metas]
        bd = base_out["domains"][dom]
        sd = spec_out["domains"][dom]

        wer_m, triples = _compute_wer_metrics(
            refs=refs,
            base_hyps=bd["texts"],
            spec_hyps=sd["texts"],
            base_ids=bd["tok_ids"],
            spec_ids=sd["tok_ids"],
            metas=metas,
        )
        all_triples.extend(triples)

        tot_clips += bd["clips"]
        tot_audio_s += bd["audio_s"]
        tot_base_wall += bd["wall_s"]
        tot_spec_wall += sd["wall_s"]
        tot_exact_tok += int(wer_m["exact_token_parity"].split("/")[0])
        tot_exact_norm += int(wer_m["exact_norm_text_parity"].split("/")[0])
        ss = sd["spec_stats"] or {}
        tot_vsteps += ss.get("verify_req_steps", 0)
        tot_emitted += ss.get("emitted", 0)
        tot_proposed += ss.get("proposed", 0)
        tot_accepted += ss.get("accepted", 0)

        per_domain_report[dom] = dict(
            clips=bd["clips"],
            audio_min=round(bd["audio_s"] / 60.0, 2),
            baseline_wall_s=bd["wall_s"],
            spec_wall_s=sd["wall_s"],
            speedup=round(bd["wall_s"] / sd["wall_s"], 3),
            baseline_audio_s_per_s=bd["audio_s_per_s"],
            spec_audio_s_per_s=sd["audio_s_per_s"],
            spec_stats=ss,
            **wer_m,
        )

    # Grand micro-averaged (word-weighted) WER across all 5 domains
    all_refs = [t[0] for t in all_triples]
    all_base = [t[1] for t in all_triples]
    all_spec = [t[2] for t in all_triples]
    g_base = jiwer.process_words(all_refs, all_base)
    g_spec = jiwer.process_words(all_refs, all_spec)
    nonempty_all = [(b, s) for b, s in zip(all_base, all_spec) if b]
    g_hyp_wer = jiwer.wer([x[0] for x in nonempty_all], [x[1] for x in nonempty_all]) * 100.0

    # Also compute macro-averaged (equal-domain-weight) WER across the 5 domains
    macro_base = sum(v["baseline_wer_pct"] for v in per_domain_report.values()) / len(per_domain_report)
    macro_spec = sum(v["spec_wer_pct"] for v in per_domain_report.values()) / len(per_domain_report)

    summary = dict(
        gpu=base_out["gpu"],
        model=VLLM_MODEL,
        head_name=head_name,
        num_spec_tokens=num_spec_tokens,
        max_num_seqs=max_num_seqs,
        normalizer="whisper_normalizer.english.EnglishTextNormalizer",
        overall=dict(
            clips_total=tot_clips,
            clips_scored_wer=len(all_refs),
            audio_hours=round(tot_audio_s / 3600.0, 2),
            ref_words=int(g_base.hits + g_base.substitutions + g_base.deletions),
            baseline_wer_micro_pct=round(g_base.wer * 100.0, 4),
            spec_wer_micro_pct=round(g_spec.wer * 100.0, 4),
            delta_wer_micro_pp=round((g_spec.wer - g_base.wer) * 100.0, 4),
            baseline_wer_macro_pct=round(macro_base, 4),
            spec_wer_macro_pct=round(macro_spec, 4),
            delta_wer_macro_pp=round(macro_spec - macro_base, 4),
            spec_vs_base_wer_pct=round(g_hyp_wer, 4),
            exact_token_parity=f"{tot_exact_tok}/{tot_clips}",
            exact_token_parity_pct=round(100.0 * tot_exact_tok / max(1, tot_clips), 3),
            exact_norm_text_parity=f"{tot_exact_norm}/{tot_clips}",
            exact_norm_text_parity_pct=round(100.0 * tot_exact_norm / max(1, tot_clips), 3),
            baseline_wall_s=round(tot_base_wall, 2),
            spec_wall_s=round(tot_spec_wall, 2),
            overall_speedup=round(tot_base_wall / tot_spec_wall, 3),
            baseline_audio_s_per_s=round(tot_audio_s / tot_base_wall, 1),
            spec_audio_s_per_s=round(tot_audio_s / tot_spec_wall, 1),
            mean_tok_per_verify_step=round(tot_emitted / max(1, tot_vsteps), 3),
            accept_rate=round(tot_accepted / max(1, tot_proposed), 5),
        ),
        domains=per_domain_report,
    )
    hf_cache.commit()
    print("\n=== Formal 5-Domain vLLM WER Summary ===\n", json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    gpu: str = "H100",
    run_id: str = "diverse_100h_v1",
    head_name: str = "conv_2x_l4",
    num_spec_tokens: int = 16,
    max_num_seqs: int = 128,
    ls_max: int = 0,
    stream_max: int = 1000,
):
    fn = run_vllm_wer_eval.with_options(gpu=gpu)
    res = fn.remote(
        run_id=run_id,
        head_name=head_name,
        num_spec_tokens=num_spec_tokens,
        max_num_seqs=max_num_seqs,
        ls_max=ls_max,
        stream_max=stream_max,
    )
    out_dir = Path("results") / run_id / f"vllm_wer_{head_name}_k{num_spec_tokens}_{gpu}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wer_summary.json").write_text(json.dumps(res, indent=2))
    print(f"Saved WER evaluation to {out_dir / 'wer_summary.json'}")
