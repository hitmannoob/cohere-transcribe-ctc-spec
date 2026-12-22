"""P0 Numerical Correctness & BF16 Variability Audit on the full 8,557-clip (17.29 h) 5-domain suite.

P0-1: Audit ALL normalized mismatches (100% of clips, zero sampling) between Baseline vLLM and
      Speculative vLLM (`method="cohere_ctc"`, K=16) via:
        - Exact first-divergence position `t_diff`
        - Teacher-forced target top-20 logprobs at `t_diff` (`top1-top2` margin, `|logp(a) - logp(b)|`,
          rank of both tokens, and B=1 baseline agreement)
        - Reference WER win/loss/tie breakdown on every normalized mismatch
        - Overlap with baseline-vs-baseline flips on the exact same clips

P0-2: Repeated Baseline-vs-Baseline runs on all 8,557 clips to measure inherent BF16 variability:
        - Base@128 (run 1) vs Base@128 (run 2, fresh subprocess, identical order)
        - Base@128 (run 1) vs Base@128 (shuffled request order — pure batch-neighbor BF16 drift)
        - Base@128 (run 1) vs Base@64 (different max_num_seqs — pure batch-size BF16 drift)
        - Base@128 (run 1) vs Spec@128 K=16 (side-by-side comparison on the exact same metrics!)

Example:
    modal run modal_p0_audit.py --gpu H100 --num-spec-tokens 16
"""
from __future__ import annotations

import json
import os
import statistics as stats
import subprocess
from pathlib import Path
import modal

from modal_vllm_wer import VLLM_MODEL, _prepare_domain_pkls, hf_cache, wer_image, work_vol

app = modal.App("cohere-2b-vllm-p0-audit")


def _compare_pair_all_domains(
    label: str,
    run_a: dict,
    run_b: dict,
    manifest: list[dict],
    meta_by_dom: dict[str, list[dict]],
    normalizer,
) -> tuple[dict, list[dict]]:
    import jiwer

    all_refs: list[str] = []
    all_a: list[str] = []
    all_b: list[str] = []
    by_dom: dict[str, dict] = {}
    norm_cases: list[dict] = []
    raw_only_cases: list[dict] = []

    tot_clips = 0
    tot_exact_tok = 0
    tot_exact_norm = 0

    for entry in manifest:
        dom = entry["domain"]
        metas = meta_by_dom[dom]
        da = run_a["domains"][dom]
        db = run_b["domains"][dom]
        n = len(metas)

        d_refs: list[str] = []
        d_a: list[str] = []
        d_b: list[str] = []
        exact_tok = 0
        exact_norm = 0
        wins_b = 0
        wins_a = 0
        ties_ref = 0

        for idx in range(n):
            ids_a = da["tok_ids"][idx]
            ids_b = db["tok_ids"][idx]
            txt_a = da["texts"][idx]
            txt_b = db["texts"][idx]
            ref = metas[idx]["ref"]

            nr = normalizer(ref).strip()
            na = normalizer(txt_a).strip()
            nb = normalizer(txt_b).strip()

            if ids_a == ids_b:
                exact_tok += 1
            if na == nb:
                exact_norm += 1

            if nr:
                d_refs.append(nr)
                d_a.append(na)
                d_b.append(nb)

            if ids_a != ids_b:
                # Find exact first diverging token index
                t_diff = 0
                lim = min(len(ids_a), len(ids_b))
                while t_diff < lim and ids_a[t_diff] == ids_b[t_diff]:
                    t_diff += 1
                tok_a = ids_a[t_diff] if t_diff < len(ids_a) else -1
                tok_b = ids_b[t_diff] if t_diff < len(ids_b) else -1

                ref_verdict = "norm_equal"
                if na != nb:
                    if nr:
                        ea = jiwer.process_words(nr, na)
                        eb = jiwer.process_words(nr, nb)
                        err_a = ea.substitutions + ea.deletions + ea.insertions
                        err_b = eb.substitutions + eb.deletions + eb.insertions
                        if err_b < err_a:
                            wins_b += 1
                            ref_verdict = "b_better"
                        elif err_a < err_b:
                            wins_a += 1
                            ref_verdict = "a_better"
                        else:
                            ties_ref += 1
                            ref_verdict = "tie"
                    else:
                        ties_ref += 1
                        ref_verdict = "empty_ref"

                case = dict(
                    pair=label,
                    domain=dom,
                    clip_idx=idx,
                    clip_id=metas[idx]["id"],
                    audio_s=round(metas[idx]["audio_s"], 2),
                    is_norm_mismatch=(na != nb),
                    ref_verdict=ref_verdict,
                    t_diff=t_diff,
                    len_a=len(ids_a),
                    len_b=len(ids_b),
                    tok_a=tok_a,
                    tok_b=tok_b,
                    shared_prefix=ids_a[:t_diff],
                    ref_norm=nr,
                    norm_a=na,
                    norm_b=nb,
                    raw_a=txt_a,
                    raw_b=txt_b,
                )
                if na != nb:
                    norm_cases.append(case)
                else:
                    raw_only_cases.append(case)

        pa = jiwer.process_words(d_refs, d_a)
        pb = jiwer.process_words(d_refs, d_b)
        nonempty = [(a, b) for a, b in zip(d_a, d_b) if a]
        hyp_wer = jiwer.wer([x[0] for x in nonempty], [x[1] for x in nonempty]) * 100.0 if nonempty else 0.0

        by_dom[dom] = dict(
            clips=n,
            exact_token_parity=f"{exact_tok}/{n}",
            exact_token_parity_pct=round(100.0 * exact_tok / n, 3),
            exact_norm_parity=f"{exact_norm}/{n}",
            exact_norm_parity_pct=round(100.0 * exact_norm / n, 3),
            norm_mismatches=n - exact_norm,
            wer_a_pct=round(pa.wer * 100.0, 4),
            wer_b_pct=round(pb.wer * 100.0, 4),
            delta_wer_pp=round((pb.wer - pa.wer) * 100.0, 4),
            b_vs_a_wer_pct=round(hyp_wer, 4),
            ref_wins_b=wins_b,
            ref_wins_a=wins_a,
            ref_ties=ties_ref,
        )
        all_refs.extend(d_refs)
        all_a.extend(d_a)
        all_b.extend(d_b)
        tot_clips += n
        tot_exact_tok += exact_tok
        tot_exact_norm += exact_norm

    ga = jiwer.process_words(all_refs, all_a)
    gb = jiwer.process_words(all_refs, all_b)
    nonempty_all = [(a, b) for a, b in zip(all_a, all_b) if a]
    g_hyp = jiwer.wer([x[0] for x in nonempty_all], [x[1] for x in nonempty_all]) * 100.0

    summary = dict(
        pair=label,
        clips=tot_clips,
        exact_token_parity=f"{tot_exact_tok}/{tot_clips}",
        exact_token_parity_pct=round(100.0 * tot_exact_tok / tot_clips, 3),
        raw_mismatches=tot_clips - tot_exact_tok,
        exact_norm_parity=f"{tot_exact_norm}/{tot_clips}",
        exact_norm_parity_pct=round(100.0 * tot_exact_norm / tot_clips, 3),
        norm_mismatches=tot_clips - tot_exact_norm,
        wer_a_micro_pct=round(ga.wer * 100.0, 4),
        wer_b_micro_pct=round(gb.wer * 100.0, 4),
        delta_wer_micro_pp=round((gb.wer - ga.wer) * 100.0, 4),
        b_vs_a_wer_pct=round(g_hyp, 4),
        ref_wins_b=sum(v["ref_wins_b"] for v in by_dom.values()),
        ref_wins_a=sum(v["ref_wins_a"] for v in by_dom.values()),
        ref_ties=sum(v["ref_ties"] for v in by_dom.values()),
        by_domain=by_dom,
    )
    return summary, norm_cases + raw_only_cases


def _summarize_audit_cases(cases: list[dict], only_norm: bool = True) -> dict:
    sub = [c for c in cases if (c["is_norm_mismatch"] if only_norm else True)]
    if not sub:
        return dict(count=0)

    gaps = [c["pair_logit_gap"] for c in sub if c["pair_logit_gap"] is not None]
    margins = [c["top1_top2_margin"] for c in sub if c["top1_top2_margin"] is not None]
    both_top2 = sum(
        1 for c in sub if c["tok_a_rank"] in (1, 2) and c["tok_b_rank"] in (1, 2)
    )
    both_top5 = sum(
        1 for c in sub if (c["tok_a_rank"] or 99) <= 5 and (c["tok_b_rank"] or 99) <= 5
    )
    gap_le_005 = sum(1 for g in gaps if g <= 0.05)
    gap_le_010 = sum(1 for g in gaps if g <= 0.10)
    gap_le_025 = sum(1 for g in gaps if g <= 0.25)
    gap_gt_050 = sum(1 for g in gaps if g > 0.50)
    gap_gt_100 = sum(1 for g in gaps if g > 1.00)
    missing_top20 = len(sub) - len(gaps)
    b1_a = sum(1 for c in sub if c["b1_agrees_with_a"])
    b1_b = sum(1 for c in sub if c["b1_agrees_with_b"])

    gaps_s = sorted(gaps)
    margins_s = sorted(margins)
    # Worst (largest logit gap) cases for inspection
    outliers = sorted(
        sub,
        key=lambda c: (c["pair_logit_gap"] is None, c["pair_logit_gap"] or 999.0),
        reverse=True,
    )[:10]

    return dict(
        count=len(sub),
        both_in_top2=f"{both_top2}/{len(sub)} ({100.0*both_top2/len(sub):.1f}%)",
        both_in_top5=f"{both_top5}/{len(sub)} ({100.0*both_top5/len(sub):.1f}%)",
        either_outside_top20=missing_top20,
        pair_logit_gap_median=round(stats.median(gaps_s), 5) if gaps_s else None,
        pair_logit_gap_mean=round(stats.mean(gaps_s), 5) if gaps_s else None,
        pair_logit_gap_p90=round(gaps_s[max(0, int(len(gaps_s) * 0.90) - 1)], 5) if gaps_s else None,
        pair_logit_gap_max=round(gaps_s[-1], 5) if gaps_s else None,
        gap_le_0_05=f"{gap_le_005}/{len(sub)}",
        gap_le_0_10=f"{gap_le_010}/{len(sub)}",
        gap_le_0_25=f"{gap_le_025}/{len(sub)}",
        gap_gt_0_50=f"{gap_gt_050}/{len(sub)}",
        gap_gt_1_00=f"{gap_gt_100}/{len(sub)}",
        top1_top2_margin_median=round(stats.median(margins_s), 5) if margins_s else None,
        b1_base_agrees_with_a=b1_a,
        b1_base_agrees_with_b=b1_b,
        b1_base_agrees_with_neither=len(sub) - b1_a - b1_b,
        largest_gap_cases=[
            dict(
                clip_id=c["clip_id"],
                domain=c["domain"],
                t_diff=c["t_diff"],
                tok_a_str=c["tok_a_str"],
                tok_b_str=c["tok_b_str"],
                tok_a_rank=c["tok_a_rank"],
                tok_b_rank=c["tok_b_rank"],
                pair_logit_gap=c["pair_logit_gap"],
                top1_top2_margin=c["top1_top2_margin"],
                ref_verdict=c["ref_verdict"],
                b1_agrees_with_a=c["b1_agrees_with_a"],
                b1_agrees_with_b=c["b1_agrees_with_b"],
                ref_norm=c["ref_norm"][:120],
                norm_a=c["norm_a"][:120],
                norm_b=c["norm_b"][:120],
            )
            for c in outliers
        ],
    )


@app.function(
    image=wer_image.add_local_python_source("modal_vllm_wer"),
    gpu="H100",
    max_containers=2,
    volumes={"/cache/huggingface": hf_cache, "/work": work_vol},
    timeout=3600,
)
def run_p0_audit(
    run_id: str = "diverse_100h_v1",
    head_name: str = "conv_2x_l4",
    num_spec_tokens: int = 16,
    ls_max: int = 0,
    stream_max: int = 1000,
) -> dict:
    from whisper_normalizer.english import EnglishTextNormalizer

    work_vol.reload()
    ckpt_path = f"/work/ckpts/{run_id}/{head_name}/best.pt"
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Draft head checkpoint not found: {ckpt_path}")

    data_dir = Path("/tmp/p0_pkls")
    manifest, meta_by_dom = _prepare_domain_pkls(ls_max=ls_max, stream_max=stream_max, out_dir=data_dir)
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    def call_worker(extra_args: list[str], use_plugin: bool) -> None:
        cmd = ["/usr/bin/python3", "/app/vllm_cohere_ctc/p0_audit_worker.py"] + extra_args
        env = os.environ.copy()
        env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        env["HF_HOME"] = "/cache/huggingface"
        env["HF_XET_HIGH_PERFORMANCE"] = "1"
        if not use_plugin:
            env["VLLM_PLUGINS"] = ""
        subprocess.run(cmd, check=True, env=env)

    # 1. Baseline @ B=128 Run 1 (isolated fresh subprocess, VLLM_PLUGINS="")
    call_worker(
        [
            "--mode", "run_domains",
            "--manifest-json", str(manifest_path),
            "--tag", "base_b128_r1",
            "--passes", "ordered",
            "--out-jsons", "/tmp/p0_base_b128_r1.json",
            "--max-num-seqs", "128",
        ],
        use_plugin=False,
    )

    # 2. Baseline @ B=128 Run 2 (identical order) + Shuffled order (batch-neighbor BF16 drift)
    call_worker(
        [
            "--mode", "run_domains",
            "--manifest-json", str(manifest_path),
            "--tag", "base_b128_r2",
            "--passes", "ordered,shuffled",
            "--out-jsons", "/tmp/p0_base_b128_r2.json,/tmp/p0_base_b128_shuf.json",
            "--max-num-seqs", "128",
        ],
        use_plugin=False,
    )

    # 3. Baseline @ B=64 (batch-size BF16 drift, zero speculative decoding)
    call_worker(
        [
            "--mode", "run_domains",
            "--manifest-json", str(manifest_path),
            "--tag", "base_b64",
            "--passes", "ordered",
            "--out-jsons", "/tmp/p0_base_b64.json",
            "--max-num-seqs", "64",
        ],
        use_plugin=False,
    )

    # 4. Speculative @ B=128, K=16
    call_worker(
        [
            "--mode", "run_domains",
            "--manifest-json", str(manifest_path),
            "--tag", f"spec_b128_k{num_spec_tokens}",
            "--passes", "ordered",
            "--out-jsons", "/tmp/p0_spec_b128.json",
            "--max-num-seqs", "128",
            "--use-spec",
            "--ckpt-path", ckpt_path,
            "--num-spec-tokens", str(num_spec_tokens),
        ],
        use_plugin=True,
    )

    base_r1 = json.loads(Path("/tmp/p0_base_b128_r1.json").read_text())
    base_r2 = json.loads(Path("/tmp/p0_base_b128_r2.json").read_text())
    base_shuf = json.loads(Path("/tmp/p0_base_b128_shuf.json").read_text())
    base_b64 = json.loads(Path("/tmp/p0_base_b64.json").read_text())
    spec_128 = json.loads(Path("/tmp/p0_spec_b128.json").read_text())

    normalizer = EnglishTextNormalizer()

    # Pairwise comparisons
    pairs = [
        ("base128_r1_vs_base128_r2", base_r1, base_r2),
        ("base128_r1_vs_base128_shuffled", base_r1, base_shuf),
        ("base128_r1_vs_base64", base_r1, base_b64),
        ("base128_r1_vs_spec128_k16", base_r1, spec_128),
    ]
    pair_summaries: dict[str, dict] = {}
    cases_by_pair: dict[str, list[dict]] = {}
    for label, ra, rb in pairs:
        s, cs = _compare_pair_all_domains(label, ra, rb, manifest, meta_by_dom, normalizer)
        pair_summaries[label] = s
        cases_by_pair[label] = cs
        print(
            f"[p0-compare] {label}: tok_parity={s['exact_token_parity']} ({s['exact_token_parity_pct']}%) "
            f"norm_parity={s['exact_norm_parity']} ({s['exact_norm_parity_pct']}%) "
            f"b_vs_a_WER={s['b_vs_a_wer_pct']}% dWER={s['delta_wer_micro_pp']:+.4f}pp "
            f"(wins_b={s['ref_wins_b']}, wins_a={s['ref_wins_a']}, ties={s['ref_ties']})",
            flush=True,
        )

    # Overlap analysis: how many spec norm mismatches also flip in baseline-vs-baseline runs?
    spec_norm_ids = {c["clip_id"] for c in cases_by_pair["base128_r1_vs_spec128_k16"] if c["is_norm_mismatch"]}
    shuf_norm_ids = {c["clip_id"] for c in cases_by_pair["base128_r1_vs_base128_shuffled"] if c["is_norm_mismatch"]}
    b64_norm_ids = {c["clip_id"] for c in cases_by_pair["base128_r1_vs_base64"] if c["is_norm_mismatch"]}
    r2_norm_ids = {c["clip_id"] for c in cases_by_pair["base128_r1_vs_base128_r2"] if c["is_norm_mismatch"]}
    any_base_flip = shuf_norm_ids | b64_norm_ids | r2_norm_ids
    overlap_with_base = spec_norm_ids & any_base_flip

    # Collect ALL mismatch cases from spec + baseline_shuffled + baseline_b64 for teacher-forced logprobs audit
    audit_input = (
        cases_by_pair["base128_r1_vs_spec128_k16"]
        + [c for c in cases_by_pair["base128_r1_vs_base128_shuffled"] if c["is_norm_mismatch"]]
        + [c for c in cases_by_pair["base128_r1_vs_base64"] if c["is_norm_mismatch"]]
        + [c for c in cases_by_pair["base128_r1_vs_base128_r2"] if c["is_norm_mismatch"]]
    )
    audit_in_path = "/tmp/p0_audit_cases_in.json"
    audit_out_path = "/tmp/p0_audit_cases_out.json"
    Path(audit_in_path).write_text(json.dumps(audit_input))

    call_worker(
        [
            "--mode", "audit_logprobs",
            "--manifest-json", str(manifest_path),
            "--audit-cases-json", audit_in_path,
            "--out-jsons", audit_out_path,
        ],
        use_plugin=False,
    )

    audited_all: list[dict] = json.loads(Path(audit_out_path).read_text())
    by_pair_audited: dict[str, list[dict]] = {}
    for c in audited_all:
        by_pair_audited.setdefault(c["pair"], []).append(c)

    spec_audited = by_pair_audited.get("base128_r1_vs_spec128_k16", [])
    shuf_audited = by_pair_audited.get("base128_r1_vs_base128_shuffled", [])
    b64_audited = by_pair_audited.get("base128_r1_vs_base64", [])

    report = dict(
        gpu=base_r1["gpu"],
        model=VLLM_MODEL,
        head_name=head_name,
        num_spec_tokens=num_spec_tokens,
        p0_bf16_variability=pair_summaries,
        p0_overlap=dict(
            spec_norm_mismatches=len(spec_norm_ids),
            base_r2_norm_mismatches=len(r2_norm_ids),
            base_shuffled_norm_mismatches=len(shuf_norm_ids),
            base_b64_norm_mismatches=len(b64_norm_ids),
            any_base_flip_union=len(any_base_flip),
            spec_mismatches_also_flipping_in_baseline=len(overlap_with_base),
            overlap_rate_pct=round(100.0 * len(overlap_with_base) / max(1, len(spec_norm_ids)), 2),
        ),
        p0_logit_margin_audit=dict(
            spec_norm_mismatches=_summarize_audit_cases(spec_audited, only_norm=True),
            spec_all_raw_mismatches=_summarize_audit_cases(spec_audited, only_norm=False),
            base_shuffled_norm_mismatches=_summarize_audit_cases(shuf_audited, only_norm=True),
            base_b64_norm_mismatches=_summarize_audit_cases(b64_audited, only_norm=True),
        ),
        all_spec_norm_mismatches=[c for c in spec_audited if c["is_norm_mismatch"]],
    )

    hf_cache.commit()
    print("\n=== P0 Audit Summary (compact) ===", flush=True)
    compact = {k: v for k, v in report.items() if k != "all_spec_norm_mismatches"}
    print(json.dumps(compact, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main(
    gpu: str = "H100",
    run_id: str = "diverse_100h_v1",
    head_name: str = "conv_2x_l4",
    num_spec_tokens: int = 16,
    ls_max: int = 0,
    stream_max: int = 1000,
):
    fn = run_p0_audit.with_options(gpu=gpu)
    res = fn.remote(
        run_id=run_id,
        head_name=head_name,
        num_spec_tokens=num_spec_tokens,
        ls_max=ls_max,
        stream_max=stream_max,
    )
    out_dir = Path("results") / run_id / f"vllm_p0_audit_{head_name}_k{num_spec_tokens}_{gpu}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "p0_audit_full.json").write_text(json.dumps(res, indent=2))
    compact = {k: v for k, v in res.items() if k != "all_spec_norm_mismatches"}
    (out_dir / "p0_audit_summary.json").write_text(json.dumps(compact, indent=2))
    print(f"Saved P0 audit to {out_dir}")
