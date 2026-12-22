# Cohere Transcribe 2.0 — One-Shot CTC Speculative Decoding (`vllm-cohere-ctc`)

**3.67×–4.11× end-to-end speedup in production vLLM V2 on H100 (`1,291–1,644× real-time`) and 2.81×–3.02× on L4, with formally lossless accuracy (`ΔWER = -0.0057 pp` across 17.29 hours / 175,304 words).**

> **Core idea:** Instead of running a draft model at every decoding step, a tiny **21.9M-param (~44 MB) CTC draft head** (`conv_2x_l4`) runs **once** on the frozen Conformer block-47 encoder states (~0.5 ms, zero extra encoder compute) to generate a single non-autoregressive transcript, which is continuously reused across autoregressive verification — even after repeated rejections — via lightweight bidirectional 2-gram realignment inside **vLLM V2** (`torch.compile` + FULL CUDA graphs + FlashAttention-3 + paged KV + continuous batching).

Full technical writeup, training ablations, P0 numerical correctness audit, and all raw benchmark JSONs: **[REPORT.md](REPORT.md)**.
Trained `conv_2x_l4` checkpoint weights: **[d-s-b/cohere-transcribe-ctc-spec](https://huggingface.co/d-s-b/cohere-transcribe-ctc-spec)**.

---

## Headline Production Results (vLLM V2, `CohereLabs/cohere-transcribe-2.0-vllm`)

### 1. Formal 5-Domain WER & Throughput Proof (H100 80GB, `max_num_seqs=128`, `K=16`, 8,557 clips = 17.29 h)

Evaluated with the standard Open ASR Leaderboard `whisper_normalizer.english.EnglishTextNormalizer`:

| Benchmark Split | Clips | Hours | Baseline WER | Speculative WER | **ΔWER (pp)** | Norm-Text Parity | Mean Tok/Step | Throughput (`Base → Spec`) | **End-to-End Speedup** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LibriSpeech test-clean` (full) | 2,619 | 5.39 h | `1.3477%` | `1.3496%` | **`+0.0019`** | 99.58% | 9.35 | `341 → 1,400 audio-s/s` | **4.11×** |
| `LibriSpeech test-other` (full) | 2,938 | 5.33 h | `2.5631%` | `2.5517%` | **`-0.0114`** | 99.59% | 7.94 | `334 → 1,242 audio-s/s` | **3.72×** |
| `AMI SDM test` (noisy far-field) | 1,000 | 0.68 h | `37.2842%` | `37.2565%` | **`-0.0276`** | 97.00% | 4.58 | `276 → 516 audio-s/s` | **1.87×** |
| `Earnings-22 test` (unseen finance) | 1,000 | 1.93 h | `7.6002%` | `7.5890%` | **`-0.0112`** | 98.80% | 7.77 | `372 → 1,267 audio-s/s` | **3.41×** |
| `GigaSpeech test` (unseen YT/pod) | 1,000 | 3.96 h | `9.2837%` | `9.2815%` | **`-0.0022`** | 99.00% | 8.22 | `409 → 1,644 audio-s/s` | **4.02×** |
| **OVERALL (Micro / Macro)** | **8,557** | **17.29 h** | **`5.865%` / `11.616%`** | **`5.860%` / `11.606%`** | **`-0.0057` / `-0.0101`** | **99.12%** | **8.12** | **`352 → 1,291 audio-s/s`** | **3.67×** |

### 2. Concurrency & GPU Sweep (400 shuffled unseen clips = 48.06 min across 5 domains, ~7.2 s mean clip)

| GPU | `max_num_seqs` | Engine (`K`) | Throughput (`audio-s/s`) | **End-to-End Speedup** | `B=1` p50 / p95 Speedup (40 clips) |
|---|---:|---|---:|---:|---:|
| **H100 80GB** | 128 | Baseline → `cohere_ctc` (`K=16`) | `348.9 → 1,126.1` | **3.23×** | `1.31×` / **`2.22×`** (`273 → 123 ms`) |
| **H100 80GB** | 64 | Baseline → `cohere_ctc` (`K=16`) | `199.6 → 667.3` | **3.34×** | — |
| **H100 80GB** | 32 | Baseline → `cohere_ctc` (`K=16`) | `130.1 → 376.9` | **2.90×** | — |
| **L4 24GB** | 64 | Baseline → `cohere_ctc` (`K=16`) | `147.5 → 414.1` | **2.81×** | `1.30×` / **`1.91×`** (`318 → 167 ms`) |
| **L4 24GB** | 32 | Baseline → `cohere_ctc` (`K=16`) | `97.2 → 293.1` | **3.02×** | — |

### 3. P0 Numerical Correctness Audit (all 8,557 clips, same H100)
- **Baseline-vs-baseline BF16 variability**: Changing only `max_num_seqs` (`128 → 64`) in vanilla vLLM (`VLLM_PLUGINS=""`) produces **76 normalized diffs** (`0.0614%` WER), and merely shuffling request order at `B=128` produces **68 diffs** (`0.0569%` WER) — matching `Spec@128 K=16` (**75 diffs**, `0.0597%` WER).
- **100% mismatch logit audit**: At the exact first diverging position `t_diff`, **100% (`156/156` raw, `75/75` norm)** of mismatches sit within the target's top-5 (**98.7% top-2**, median gap `0.0625` ≈ 1 BF16 ULP, max `0.6875` vs. `0.8125` for vanilla `Base@64`), and isolated `B=1` baseline agrees slightly *more* often with `Spec@128` (`38/75`) than with `Base@128` (`36/75`).

---

## Quickstart: `vllm serve` (Zero-Fork Plugin)

Inside the official `vllm/vllm-openai:cohere-asr-v2` container, install this package into vLLM's Python (registers `method="cohere_ctc"` via `vllm.general_plugins`) and pass `--speculative-config`:

```bash
pip install --no-deps --no-build-isolation -e .

VLLM_USE_V2_MODEL_RUNNER=1 vllm serve CohereLabs/cohere-transcribe-2.0-vllm \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 \
  --speculative-config '{"method":"cohere_ctc","num_speculative_tokens":16,"speculator_options":{"ckpt_path":"hf://d-s-b/cohere-transcribe-ctc-spec/conv_2x_l4_best.pt"}}'
```

*(You can also pass a local path to `conv_2x_l4_best.pt` instead of `hf://...`.)*

> **Current scope:** `conv_2x_l4` is distilled for **English (`en`) + `verbatim` mode** on 100% real human voices (91.8 h across 7 domains + real ESC-50 noise/reverb/telephony). `clean` mode, non-English languages, `language=auto`, and 80 ms word timestamps alongside `method="cohere_ctc"` are not yet covered.

---

## Repository Structure

```text
vllm_cohere_ctc/          # Zero-fork vLLM V2 general plugin (`method="cohere_ctc"`)
  plugin.py               # Entry point + CohereASRModel.get_encoder_outputs hook
  config.py               # CohereCTCSpeculatorConfig
  speculator.py           # BaseSpeculator + packed D2H + pinned H2D + DraftAligner
  bench.py                # Standalone vLLM throughput & B=1 latency runner
  wer_bench.py            # Per-domain vLLM WER runner
  p0_audit_worker.py      # P0 baseline-vs-baseline & logprobs audit worker
draft_head/               # Distillation, CTC head architectures, training & HF verifier
  heads.py                # CTCDraftHead (`linear`, `conv`, `conformer`, 1x/2x)
  augment.py              # Real ESC-50 noise, diffuse reverb & 8 kHz telephony
  distill.py              # Teacher distillation + SHA-1 dedup + CTC feasibility check
  train.py                # FP32 CTCLoss training + dedup & val-leakage removal
  verifier.py             # Bidirectional 2-gram DraftAligner + HF KV-rollback verifier
  eval_bench.py           # HF multi-domain & batched evaluation
  bench_100h.py           # 109.8-hour static B=32 multi-domain benchmark
  continuous_batch.py     # HF continuous-batching prototype
modal_pipeline.py         # Modal pipeline (distill, train, HF eval, 100h, continuous)
modal_vllm_bench.py       # Modal vLLM V2 concurrency & B=1 sweeps (H100 / L4)
modal_vllm_wer.py         # Modal 5-domain formal WER & ΔWER evaluation
modal_p0_audit.py         # Modal P0 numerical correctness & BF16 variability audit
results/                  # Summary JSON benchmark outputs
REPORT.md                 # Full technical report & reproduction commands
```

---

## License

Code in this repository is licensed under the [Apache-2.0 License](LICENSE). Base model weights (`CohereLabs/cohere-transcribe-2.0` / `CohereLabs/cohere-transcribe-2.0-vllm`) remain subject to Cohere's model license.
