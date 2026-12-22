# Cohere Transcribe 2.0 — CTC Draft Head Report

End-to-end speculative decoding build, multi-domain distillation, head scaling, and real GPU benchmarks for `CohereLabs/cohere-transcribe-2.0` (`en`, `verbatim`, `transformers 5.27.1`, `torch 2.16.0+cu132`, BF16 eager SDPA).

---

## Executive Summary: v1 (`ls100_v1`) → v2 (`diverse_100h_v1`)

| Metric (HF PyTorch, `W=16`, real KV rollback + realignment) | v1 (`conv_2x`, 14.5 h clean LS) | **v2 (`conv_2x_l4`, 91.8 h 7-domain + dedup + bidir aligner)** |
|---|---:|---:|
| `B=1` Exact greedy parity vs D0 | 100.0% (100/100 LS clean) | **100.0% (125/125 across 5 domains)** |
| `B=1` Mean tokens/pass (accepted draft + 1) | 7.88 (L4) / 7.67 (H100) | **10.00 (L4) / 9.92 (H100)** (p50: **10.0**) |
| `B=1` Mean accepted draft tokens/pass | 6.88 (L4) / 6.67 (H100) | **9.00 (L4) / 8.92 (H100)** |
| `B=1` Acceptance rate (`W=16`) | 61.6% | **73.8%** |
| **L4 `B=1` aggregate speedup** | 2.39× full (3.75× dec) | **3.48× full (7.16× dec)** |
| **L4 `B=1` p50 full latency (D0 → Spec)** | 549.7 → 208.2 ms (2.64×) | **617.9 → 186.1 ms (3.32×)** |
| **H100 `B=1` aggregate speedup** | 1.59× full (2.05× dec) | **1.94× full (2.83× dec)** |
| **L4 `B=32` replicated throughput (4-clip sweep)** | 359.0 audio-s/s (1.76×) | **420.7 audio-s/s (1.69× full / 6.61× dec)** |
| **H100 `B=32` replicated throughput (4-clip sweep)** | 1,245.8 audio-s/s (2.20×) | **1,925.4 audio-s/s (2.12× full / 5.41× dec)** |

*Comparison note: v1 `B=1` was evaluated on 100 clean LibriSpeech clips (`D0 p50 = 549.7 ms`), whereas v2 `B=1` was evaluated on a harder 125-clip 5-domain suite (`D0 p50 = 617.9 ms`, adding `LS other`, `AMI SDM`, `Earnings-22`, and `GigaSpeech`). The `B=32` rows come from each run's 4-clip replicated batched latency sweep (see Section 3).*

### Headline Production Results — Native vLLM V2 Plugin (`CohereLabs/cohere-transcribe-2.0-vllm`)

Zero-fork `vllm.general_plugins` integration (`method="cohere_ctc"`, `torch.compile` + FULL CUDA graphs + FlashAttention-3 + paged KV + continuous batching), evaluated across three distinct benchmarks:

- **17.29-hour / 8,557-clip 5-domain WER & throughput suite (H100, `max_num_seqs=128`, `K=16`)**: **`1,291.2 audio-s/s`** (**3.67× end-to-end speedup**, `176.8 s → 48.2 s`; **`4.11×`** on full `LS clean`, **`4.02×`** on `GigaSpeech`, **`3.72×`** on full `LS other`, **`3.41×`** on `Earnings-22`, **`1.87×`** on `AMI SDM`), with **`ΔWER = -0.0057 pp`** (`5.865% → 5.860%` micro WER across 175,304 words, `99.12%` normalized-text parity).
- **400-clip (48.06 min, 5-domain, ~7.2 s mean clip) concurrency sweep**:
  - **H100 (`max_num_seqs=128`)**: `348.9 → 1,126.1 audio-s/s` (**3.23× end-to-end**, `4,860 tok/s`, `K=16`, `97.75%` exact token parity; at `K=12`: `1,084.9 audio-s/s`, **3.11×**, `99.00%` parity).
  - **H100 (`max_num_seqs=64`, `K=16`)**: `199.6 → 667.3 audio-s/s` (**3.34× end-to-end**, `8.18 tok/verify step`, `98.25%` parity).
  - **L4 (`max_num_seqs=64`, `K=16`)**: `147.5 → 414.1 audio-s/s` (**2.81× end-to-end**; **3.02×** at `max_num_seqs=32`). At these tested concurrencies on ~7.2 s utterances, an accelerated L4 at `max_num_seqs=64` (`414.1 audio-s/s`) exceeds an unaccelerated H100 at `max_num_seqs=128` (`348.9 audio-s/s`) — noting that H100 is still scaling strongly across `B=32 → 64 → 128` (`130 → 200 → 349 audio-s/s`) and retains substantial headroom at higher concurrencies (e.g., Cohere's `--max-num-seqs 1024`).
- **40-clip `B=1` single-request latency (subset of the 400-clip suite, `K=16`)**: H100 `p50: 143.7 → 109.8 ms` (**1.31×**), **`p95: 273.1 → 122.8 ms` (2.22×)**; L4 `p50: 184.9 → 142.7 ms` (**1.30×**), **`p95: 317.7 → 166.7 ms` (1.91×)**.

---

## 1. v2 Diverse Real-Human Distillation & Deduplication (`diverse_100h_v1`)

100% real human voices (zero AI/TTS), distilled across 2 parallel H100s (`max_containers=2`, length-bucketed `batch_size=40`) with raw-argmax teacher targets (`D0`) and cached normalized block-47 encoder states ([distill_summary.json](results/diverse_100h_v1/distill_summary.json)):

- **Train (32,000 clips, 91.83 h audio):**
  - `edinburghcstr/ami` `sdm/train` (5,000) — noisy far-field conference rooms, reverb, fillers, short confirmations
  - `edinburghcstr/ami` `ihm/train` (3,000, disjoint offset `15000`) — close-mic conversational meetings
  - `MLCommons/peoples_speech` `dirty/train` (6,000) + `clean/train` (4,000) — noisy web/radio/podcasts/hearings/lectures
  - `facebook/voxpopuli` `en/train` (5,000) — diverse non-native European English accents, formal speech & proper nouns
  - `openslr/librispeech_asr` `other/train.500` (5,000) + `clean/train.100` (4,000) — accented & clean read speech
  - **Acoustic augmentation ([augment.py](draft_head/augment.py)):** 500 real `ashraq/esc50` environmental noises (traffic, rain, crowd, sirens, typing, engines) + diffuse room reverb + 8 kHz telephony band-limiting applied *before* the 2B teacher.
- **CTC Feasibility:** `31,994 / 32,000` feasible at 1× (`0.019%` infeasible); **`32,000 / 32,000` (100.0%) feasible at 2×**.
- **Deduplication ([distill.py](draft_head/distill.py), [train.py](draft_head/train.py)):** waveform SHA-1 dedup during distillation + cross-worker ID, audio-hash, `>= 6`-token sequence dedup, and train-vs-val leakage removal → **31,917 unique train** (74 sequence dupes + 9 val-leakage clips removed) and **797 unique val** (3 dupes removed).

---

## 2. Draft Head Architecture Comparison (Modal H100, 15 epochs on 91.8 h)

Trained with FP32 `CTCLoss(blank=16384, zero_infinity=False)` ([train_results.json](results/diverse_100h_v1/train_results.json)) on 797 multi-domain val clips (`LS clean`, `LS other`, `AMI SDM`, `VoxPopuli EN`):

| Head | Architecture | Params | Train Time | Val CTC Loss | Val TER | Exact Full-Utterance Match | Mean Prefix Match |
|---|---|---:|---:|---:|---:|---:|---:|
| `conv_2x` | 2-block DW-Conv (`d=512, k=5`, 2×) | 11.2M | 6m 55s | 0.427 | 5.52% | 43.8% | 13.69 tokens |
| **`conv_2x_l4`** | **4-block DW-Conv (`d=768, k=7`, 2×)** | **21.9M** | **9m 16s** | 0.401 | **5.30%** | **45.8%** | **14.36 tokens** |
| `conformer_2x` | 3 Conformer (`d=768, h=12, k=7`) + 1 Conv (2×) | 29.0M | 9m 40s | **0.377** | 6.28% | 40.8% | 13.11 tokens |

`conv_2x_l4` won clearly: the frozen 48-layer Cohere Conformer already provides deep global context, so sharper local `kernel=7` depthwise-separable Conv + 2× upsampling preserves tight acoustic frame alignment while being smaller and faster.

---

## 3. Real 5-Domain Speculative Decoding Benchmark (`conv_2x_l4` + Bidirectional Aligner)

Evaluated end-to-end from raw 16 kHz audio with real KV cache rollback (`cache.crop(-(k - accepted))`) and bidirectional 2-gram + 1-gram anchor realignment ([eval_conv_2x_l4_diverse_L4](results/diverse_100h_v1/eval_conv_2x_l4_diverse_L4), [eval_conv_2x_l4_diverse_H100](results/diverse_100h_v1/eval_conv_2x_l4_diverse_H100)).

### Per-Domain Breakdown (`B = 1, W = 16`, 125 unseen test clips)

| Domain (25 clips each) | Seen in Train? | Exact | L4 Tok/Pass (Accepted) | Acc Rate | Max Rollbacks | **L4 Dec / Full Speedup** | **H100 Dec / Full Speedup** |
|---|:---:|:---:|---:|---:|---:|---:|---:|
| `LibriSpeech test-clean` | Yes | 25/25 | **10.95** (9.95) | 83.3% | 5 | **8.55× / 3.52×** | 3.55× / 1.96× |
| `LibriSpeech test-other` | Yes | 25/25 | **11.24** (10.24) | 82.2% | 6 | **8.02× / 3.31×** | 2.44× / 1.79× |
| `AMI SDM` (noisy far-field meetings) | Yes | 25/25 | **7.69** (6.69) | 62.3% | 6 | **4.41× / 2.24×** | 2.27× / 1.62× |
| **`Earnings-22`** (telephony financial calls) | **No (unseen)** | 25/25 | **9.29** (8.29) | 73.9% | 7 | **6.39× / 2.95×** | 2.95× / 1.97× |
| **`GigaSpeech`** (YouTube / podcasts) | **No (unseen)** | 25/25 | **10.83** (9.83) | 67.0% | 19 | **7.85× / 4.78×** | 2.77× / 2.14× |
| **ALL 125 CLIPS** | — | **125/125** | **10.00 (9.00)** | **73.8%** | — | **7.16× / 3.48×** | **2.83× / 1.94×** |

### Window Scaling (`B = 1`, 125 clips)

| Window | L4 Mean Tok/Pass | L4 Full Speedup (Dec) | L4 p50 Latency | H100 Full Speedup (Dec) | H100 p50 Latency |
|---:|---:|---:|---:|---:|---:|
| `W=4` | 4.10 | 2.47× (3.76×) | 265.1 ms | 1.47× (1.72×) | 225.7 ms |
| `W=8` | 6.32 | 3.03× (5.23×) | 219.9 ms | 1.62× (2.03×) | 216.9 ms |
| `W=12` | 8.19 | 3.30× (6.29×) | 201.1 ms | 1.77× (2.37×) | 189.9 ms |
| **`W=16`** | **10.00** | **3.48× (7.16×)** | **186.1 ms** (D0: 617.9 ms) | **1.94× (2.83×)** | **171.2 ms** (D0: 323.8 ms) |

### Batched Latency Sweep (`W = 16`, 4 replicated clips, 8 measured trials)

Four clips evenly spaced by duration across the 125-clip suite (`ls_clean` 1.94 s / 9 tok, `earnings22` 3.68 s / 10 tok, `earnings22` 9.22 s / 32 tok, and `ls_clean` 23.32 s / 82 tok), each replicated across batch size `B`:

| Batch | L4 Dec Speedup | L4 Full Speedup | L4 Throughput | H100 Dec Speedup | H100 Full Speedup | H100 Throughput |
|---:|---:|---:|---:|---:|---:|---:|
| `B=1` | 7.35× | **3.18×** | 41.9 audio-s/s | 7.24× | **3.07×** | 105.0 audio-s/s |
| `B=8` | 7.41× | **2.74×** | 263.8 audio-s/s | 5.71× | **2.77×** | 748.6 audio-s/s |
| `B=16` | 5.83× | **2.10×** | 347.6 audio-s/s | 5.53× | **2.50×** | 1,283.9 audio-s/s |
| `B=32` | 6.61× | **1.69×** | **420.7 audio-s/s** | 5.41× | **2.12×** | **1,925.4 audio-s/s** |

*Why `B=1` H100 full speedup is `3.07×` here vs. `1.94×` on the 125-clip suite: this 4-clip sweep is weighted toward longer clean/financial utterances (up to `23.32 s` / 82 tokens, which hits `4.84×` full speedup as decode dominates over fixed encoder/launch time) and does not include short/noisy `AMI SDM` clips.*

---

## 4. 109.8-Hour Multi-Domain Benchmark & Continuous Batching (H100)

### 4A. 109.8-Hour Heterogeneous Static `B = 32` Sweep (`37,555` unseen clips, `1.61M` tokens)

Evaluated across 9 unseen disjoint splits / 7 real-human domains using 2 parallel H100 workers running disjoint splits for wall-clock speed; all throughputs below are **per-H100 (single-GPU equivalent)**, computed by summing raw GPU timings (`enc_ms + dec_ms`) across shards ([bench100h_conv_2x_l4_H100.json](results/diverse_100h_v1/bench100h_conv_2x_l4_H100.json)):

| Unseen Split | Clips | Hours | Exact Parity | Mean Tok/Pass (Accepted) | Static `B=32` Dec / Full Speedup | Static `B=32` Throughput (per H100) |
|---|---:|---:|---:|---:|---:|---:|
| `LibriSpeech clean-360` | 10,000 | 34.85 h | 98.85% | **9.28** (8.28) | 1.72× / 1.50× | 969.9 audio-s/s |
| `LibriSpeech clean-test` | 2,619 | 5.39 h | 99.39% | **9.13** (8.13) | 1.23× / 1.17× | 464.5 audio-s/s |
| `LibriSpeech other-500` | 6,000 | 20.03 h | 99.08% | **9.18** (8.18) | 1.63× / 1.45× | 874.3 audio-s/s |
| `LibriSpeech other-test` | 2,938 | 5.33 h | 99.42% | **7.75** (6.75) | 1.14× / 1.10× | 424.7 audio-s/s |
| `VoxPopuli EN` (accents) | 3,999 | 11.44 h | 99.35% | **9.36** (8.36) | 1.60× / 1.44× | 644.5 audio-s/s |
| `People's Speech dirty` | 5,000 | 19.74 h | 97.24% | **7.34** (6.34) | 1.57× / 1.44× | 819.6 audio-s/s |
| `GigaSpeech` (unseen YouTube/pod) | 1,500 | 5.74 h | 98.60% | **7.81** (6.81) | 1.52× / 1.40× | 722.7 audio-s/s |
| `Earnings-22` (unseen telephony) | 2,000 | 4.63 h | 98.40% | **6.98** (5.98) | 1.16× / 1.12× | 621.0 audio-s/s |
| `AMI SDM` (noisy far-field) | 3,499 | 2.64 h | 98.69% | **3.86** (2.86) | 0.78× / 0.82× | 191.5 audio-s/s |
| **TOTAL** | **37,555** | **109.80 h** | **98.76%** | **8.24 (7.24)** | **1.45× / 1.33×** | **712.8 audio-s/s** (D0: 534.6) |

*Note: All sampled mismatches (1.24% of clips) were BF16 optional punctuation/comma logit tie-breaks across query lengths `1` vs `17` (zero KV cache errors across 1.61M tokens). Static `B=32` speedup is straggler-limited because 31 finished clips wait on the slowest clip in each batch.*

### 4B. True Continuous Batching (`B = 32, 16, 8, 4, 1`, H100, 400 diverse clips = 48.1 min)

Evaluated with immediate EOS slot eviction + mini-prefill refill ([continuous_batch.py](draft_head/continuous_batch.py), [continuous_batch_summary.json](results/diverse_100h_v1/continuous_conv_2x_l4_H100/continuous_batch_summary.json)) across 400 randomly shuffled clips (80 each from `LS clean`, `LS other`, `AMI SDM`, `Earnings-22`, `GigaSpeech`; encode = `4.08 s`, draft head = `0.11 s`):

| Active Batch | Exact Parity | Mean Tok/Pass (Accepted) | Decode Steps (`D0 → Spec`) | **Dec Speedup** | **Full Speedup** | Throughput (`D0 → Spec`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`B=32`** | **99.25%** | **7.57** (6.57) | **436 → 93** (**4.69× fewer**) | **3.54×** | **2.59×** | `101.8 → 263.9 audio-s/s` |
| `B=16` | 99.50% | 7.57 (6.57) | 801 → 120 (6.68× fewer) | **2.06×** | **1.75×** | `115.5 → 202.5 audio-s/s` |
| `B=8` | 99.25% | 7.58 (6.58) | 1,549 → 173 (8.95× fewer) | **1.73×** | **1.56×** | `101.9 → 159.5 audio-s/s` |
| `B=4` | 99.00% | 7.56 (6.56) | 3,031 → 335 (9.05× fewer) | **1.62×** | **1.52×** | `74.8 → 113.9 audio-s/s` |
| `B=1` | 99.25% | 7.55 (6.55) | 12,043 → 1,249 (9.64× fewer) | **1.93×** | **1.85×** | `29.6 → 55.0 audio-s/s` |

*Continuous batching jumped H100 `B=32` speedup from **1.45× dec / 1.33× full (static)** → **3.54× dec / 2.59× full (continuous)** even with pure-Python HF `DynamicCache` splicing overhead (~30 ms/refill). A paged-KV serving engine (e.g. vLLM) eliminates that Python splice cost and captures the full **4.7×–9.6× step reduction**.*

---

## 5. Production vLLM V2 Integration (`method="cohere_ctc"`)

We implemented a **zero-fork vLLM V2 plugin** ([pyproject.toml](pyproject.toml), [vllm_cohere_ctc/](vllm_cohere_ctc/)) for the official `vllm/vllm-openai:cohere-asr-v2` container (`vLLM V2 Model Runner`, `CohereLabs/cohere-transcribe-2.0-vllm`):

- **Registration ([vllm_cohere_ctc/plugin.py](vllm_cohere_ctc/plugin.py), [config.py](vllm_cohere_ctc/config.py))**: Registers `method="cohere_ctc"` via `[project.entry-points."vllm.general_plugins"]` and `register_speculative_method`, discovered automatically in `MainProcess`, `EngineCore`, and GPU worker subprocesses.
- **Zero extra encoder work**: Hooks `CohereASRModel.get_encoder_outputs` right after `self.encoder(..., packed_output=True)` (the exact normalized 1280-dim Conformer states *before* `encoder_decoder_proj` 1280→1024), so our already-trained `conv_2x_l4` checkpoint drops straight onto vLLM with zero retraining and ~0.5 ms head latency.
- **Native V2 Speculator ([vllm_cohere_ctc/speculator.py](vllm_cohere_ctc/speculator.py))**: Implements `BaseSpeculator` with bidirectional 2-gram `DraftAligner`, single packed D2H transfer + pinned H2D staging buffer, valid-token EOS padding, and full compatibility with `torch.compile`, `FULL_DECODE_ONLY` CUDA graphs, FlashAttention-3, paged KV, and continuous batching.

### End-to-End vLLM V2 Benchmarks (400 shuffled unseen clips = 48.06 min, 5 diverse domains)

Evaluated in isolated clean `/usr/bin/python3` subprocesses (baseline runs with `VLLM_PLUGINS=""`) on identical 400 clips (80 each from `LS clean`, `LS other`, `AMI SDM`, unseen `Earnings-22`, unseen `GigaSpeech`) using `CohereAsrV2`'s exact `en + verbatim` prompt tokens (`[13764, 7, 4, 5, 221, 62]`, `temperature=0.0`, `dtype=bfloat16`). Raw results: [H100 sweep](results/diverse_100h_v1/vllm_conv_2x_l4_H100/vllm_sweep.json), [L4 sweep](results/diverse_100h_v1/vllm_conv_2x_l4_L4/vllm_sweep.json).

| GPU | `max_num_seqs` | Engine (`K`) | 48.1-min Wall Time | Throughput (`audio-s/s`) | Decode `tok/s` | **End-to-End Speedup** | Mean Tok / Verify Step | Exact Token Parity |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **H100 80GB** | **128** | Baseline vLLM | `8.266 s` | `348.9× RT` | `1,505` | 1.00× | 1.00 | — |
| **H100 80GB** | **128** | **`cohere_ctc` (`K=16`)** | **`2.561 s`** | **`1,126.1× RT`** | **`4,860`** | **3.23×** | **8.03** | **391/400 (97.75%)** |
| **H100 80GB** | **128** | **`cohere_ctc` (`K=12`)** | **`2.658 s`** | **`1,084.9× RT`** | **`4,683`** | **3.11×** | **7.33** | **396/400 (99.00%)** |
| **H100 80GB** | **64** | Baseline vLLM | `14.450 s` | `199.6× RT` | `861` | 1.00× | 1.00 | — |
| **H100 80GB** | **64** | **`cohere_ctc` (`K=16`)** | **`4.321 s`** | **`667.3× RT`** | **`2,882`** | **3.34×** | **8.18** | **393/400 (98.25%)** |
| **H100 80GB** | **32** | Baseline vLLM | `22.157 s` | `130.1× RT` | `562` | 1.00× | 1.00 | — |
| **H100 80GB** | **32** | **`cohere_ctc` (`K=16`)** | **`7.652 s`** | **`376.9× RT`** | **`1,627`** | **2.90×** | **8.13** | **391/400 (97.75%)** |
| **L4 24GB** | **64** | Baseline vLLM | `19.545 s` | `147.5× RT` | `637` | 1.00× | 1.00 | — |
| **L4 24GB** | **64** | **`cohere_ctc` (`K=16`)** | **`6.964 s`** | **`414.1× RT`** | **`1,786`** | **2.81×** | **8.17** | **390/400 (97.50%)** |
| **L4 24GB** | **32** | Baseline vLLM | `29.666 s` | `97.2× RT` | `419` | 1.00× | 1.00 | — |
| **L4 24GB** | **32** | **`cohere_ctc` (`K=16`)** | **`9.840 s`** | **`293.1× RT`** | **`1,265`** | **3.02×** | **8.12** | **393/400 (98.25%)** |

#### Single-Request (`B = 1`) Latency in vLLM (40 diverse unseen clips)

| GPU | `K` | `p50` (`Base → Spec`) | `p95` (`Base → Spec`) | `mean` (`Base → Spec`) | Mean Tok / Verify Step |
|---|---:|---:|---:|---:|---:|
| **H100 80GB** | **16** | `143.7 → 109.8 ms` (**1.31×**) | `273.1 → 122.8 ms` (**2.22×**) | `168.5 → 110.3 ms` (**1.53×**) | **9.06** |
| **H100 80GB** | **12** | `143.7 → 108.1 ms` (**1.33×**) | `273.1 → 124.4 ms` (**2.19×**) | `168.5 → 108.3 ms` (**1.56×**) | **7.84** |
| **L4 24GB** | **16** | `184.9 → 142.7 ms` (**1.30×**) | `317.7 → 166.7 ms` (**1.91×**) | `212.2 → 144.8 ms` (**1.47×**) | **8.68** |

*Parity note: All 75 normalized mismatches (`0.88%` of clips) and 156 raw token mismatches (`1.82%`) were audited end-to-end below — matching vanilla baseline-vs-baseline BF16 scheduling variability (`76` norm mismatches between `Base@128` and `Base@64`, `68` from merely shuffling request order at `B=128`), with `100%` of divergences inside the target's top-5 (`98.7%` top-2, median gap `0.0625` = ~1 BF16 ULP, zero KV/alignment bugs).*

### Formal 5-Domain WER & ΔWER Verification (8,557 clips = 17.29 hours, 175,304 ref words)

Evaluated on H100 (`max_num_seqs=128`, `K=16`, [modal_vllm_wer.py](modal_vllm_wer.py), [wer_summary.json](results/diverse_100h_v1/vllm_wer_conv_2x_l4_k16_H100/wer_summary.json)) using the standard Open ASR Leaderboard `whisper_normalizer.english.EnglishTextNormalizer`:

| Benchmark Split | Clips | Hours | Ref Words | Baseline WER | Speculative WER | **ΔWER (pp)** | `WER(Spec vs Base)` | Norm-Text Parity | Mean Tok/Step | vLLM Throughput (`Base → Spec`) | **End-to-End Speedup** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LibriSpeech test-clean` (full) | 2,619 | 5.39 h | 52,758 | `1.3477%` | `1.3496%` | **`+0.0019`** | `0.0285%` | **99.58%** | **9.35** | `341 → 1,400 audio-s/s` | **4.11×** |
| `LibriSpeech test-other` (full) | 2,938 | 5.33 h | 52,554 | `2.5631%` | `2.5517%` | **`-0.0114`** | `0.0286%` | **99.59%** | **7.94** | `334 → 1,242 audio-s/s` | **3.72×** |
| `AMI SDM test` (noisy far-field) | 1,000 | 0.68 h | 7,239 | `37.2842%` | `37.2565%` | **`-0.0276`** | `0.6234%` | **97.00%** | **4.58** | `276 → 516 audio-s/s` | **1.87×** |
| `Earnings-22 test` (unseen finance) | 1,000 | 1.93 h | 17,868 | `7.6002%` | `7.5890%` | **`-0.0112`** | `0.0943%` | **98.80%** | **7.77** | `372 → 1,267 audio-s/s` | **3.41×** |
| `GigaSpeech test` (unseen YT/pod) | 1,000 | 3.96 h | 44,885 | `9.2837%` | `9.2815%` | **`-0.0022`** | `0.0245%` | **99.00%** | **8.22** | `409 → 1,644 audio-s/s` | **4.02×** |
| **OVERALL (Micro / Macro)** | **8,557** | **17.29 h** | **175,304** | **`5.865%` / `11.616%`** | **`5.860%` / `11.606%`** | **`-0.0057` / `-0.0101`** | **`0.0597%`** | **99.12%** | **8.12** | **`352 → 1,291 audio-s/s`** (`176.8s → 48.2s`) | **3.67×** |

### P0 Numerical Correctness & Inherent BF16 Variability Audit (all 8,557 clips, same H100)

To prove the 75 normalized mismatches (156 raw token mismatches) are inherent BF16 non-associativity rather than any speculator, aligner, or KV-rollback bug, we ran repeated vanilla baseline-vs-baseline controls (`VLLM_PLUGINS=""`) and audited **100% of mismatches** via teacher-forced target `logprobs=20` at the exact first diverging position `t_diff` plus isolated `B=1` baseline verification ([modal_p0_audit.py](modal_p0_audit.py), [p0_audit_summary.json](results/diverse_100h_v1/vllm_p0_audit_conv_2x_l4_k16_H100/p0_audit_summary.json), [p0_audit_full.json](results/diverse_100h_v1/vllm_p0_audit_conv_2x_l4_k16_H100/p0_audit_full.json)):

#### P0-2: Baseline-vs-Baseline Inherent BF16 Variability (all 8,557 clips, 175,304 words)

| Comparison (same physical H100) | Exact Token Parity | Raw Diffs | Exact Norm-Text Parity | **Norm Diffs** | `WER(B vs A)` | **ΔWER (micro)** | Ref Wins (`B / A / Tie`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base@128 (run 1)` vs `Base@128 (run 2, identical order)` | **100.000%** (`8,557/8,557`) | **0** | **100.000%** (`8,557/8,557`) | **0** | `0.0000%` | `0.0000 pp` | `0 / 0 / 0` |
| `Base@128 (run 1)` vs `Base@128 (shuffled order)` | **98.259%** (`8,408/8,557`) | **149** | **99.205%** (`8,489/8,557`) | **68** | `0.0569%` | `-0.0011 pp` | `24 / 26 / 18` |
| `Base@128 (run 1)` vs `Base@64` (batch size change only) | **98.235%** (`8,406/8,557`) | **151** | **99.112%** (`8,481/8,557`) | **76** | `0.0614%` | `-0.0086 pp` | `28 / 24 / 24` |
| **`Base@128 (run 1)` vs `Spec@128 (K=16)`** | **98.177%** (`8,401/8,557`) | **156** | **99.124%** (`8,482/8,557`) | **75** | `0.0597%` | `-0.0057 pp` | `28 / 21 / 26` |

- Vanilla vLLM is **100.000% bit-deterministic** across fresh subprocesses when given identical batch ordering (`0/8,557` diffs), yet merely **shuffling request order at identical `B=128`** produces **68 normalized mismatches (`0.0569%` WER)**, and changing **`max_num_seqs` from `128 → 64`** produces **76 normalized mismatches (`0.0614%` WER)** — slightly *more* than `Spec@128 K=16` (`75` norm mismatches, `0.0597%` WER).
- **57.3% (`43/75`)** of the speculative normalized mismatches are the exact same borderline utterances that already flip between vanilla baseline runs (`Base@128` vs `Base@128_shuffled` / `Base@64`).

#### P0-1: Complete Audit of All 75 Normalized Mismatches (and All 156 Raw Mismatches)

Teacher-forced target `logprobs=20` at exact first divergence `t_diff` (`prompt + shared_prefix`):

| Audit Metric at `t_diff` | **`Base@128` vs `Spec@128` (75 norm)** | **`Base@128` vs `Spec@128` (156 raw)** | **`Base@128` vs `Base@128_shuf` (68 norm)** | **`Base@128` vs `Base@64` (76 norm)** |
|---|---:|---:|---:|---:|
| Both tokens in target **Top-2** | **74 / 75 (98.7%)** | **154 / 156 (98.7%)** | 65 / 68 (95.6%) | 73 / 76 (96.1%) |
| Both tokens in target **Top-5** | **75 / 75 (100.0%)** | **156 / 156 (100.0%)** | 68 / 68 (100.0%) | 76 / 76 (100.0%) |
| Either token outside Top-20 | **0 / 75 (0.0%)** | **0 / 156 (0.0%)** | 0 / 68 (0.0%) | 0 / 76 (0.0%) |
| Median `|logp(a) − logp(b)|` | **0.0625** | **0.1250** | 0.0625 | 0.0625 |
| p90 `|logp(a) − logp(b)|` | **0.2500** | **0.1250** | 0.1875 | 0.1875 |
| Max `|logp(a) − logp(b)|` (`> 1.0`) | **0.6875** (`0/75`) | **0.6875** (`0/156`) | 0.4375 (`0/68`) | **0.8125** (`0/76`) |
| Isolated `B=1` baseline agrees (`A` vs `B`) | **36 Base vs 38 Spec** (1 neither) | **86 Base vs 68 Spec** (2 neither) | 30 vs 37 (1 neither) | 35 vs 40 (1 neither) |

- **Zero anomalies**: All 156 raw / 75 normalized mismatches lie within the target's top-5 (`98.7%` top-2; the single non-top-2 norm mismatch, `earnings22_881` at `t=0`, has `gap = 0.0625` with `Spec` ranked #1 and `Base` ranked #3), with a max gap (`0.6875`) smaller than vanilla `Base@128 vs Base@64` (`0.8125`).
- **Isolated `B=1` baseline agrees slightly more often with `Spec@128` (`38/75`) than with `Base@128` (`36/75`)**, including on the single largest-gap case (`ami_sdm_141`, gap `0.6875`, where both teacher-forced rank #1 and `B=1` baseline agree with `Spec`).

### Scope, Limitations & Production `vllm serve` Deployment

- **Language & mode scope**: `conv_2x_l4` is currently distilled for **English (`en`) + `verbatim` mode only**. Serving `clean` mode, Cohere's other 13 languages, or `language=auto` requires either per-request bypass/fallback or multi-mode/multilingual draft-head training.
- **Word timestamps**: Cohere's optional 80 ms word-level timestamps (`timestamp_granularities[]=word` / `aux_ctc` alignment capture in `CohereASRModelState`) have not yet been tested concurrently with `method="cohere_ctc"`; all benchmarks above evaluated standard transcription.
- **High-concurrency H100 ceiling**: Our vLLM concurrency sweep tested up to `max_num_seqs=128` on ~7.2 s clips, where H100 throughput is still scaling strongly (`130 → 200 → 349 audio-s/s` baseline; `377 → 667 → 1,126 audio-s/s` speculative). Saturated `max_num_seqs=256–1024` scaling remains to be measured.

Inside `vllm/vllm-openai:cohere-asr-v2`, install this package into vLLM's Python and pass `--speculative-config`:

```bash
pip install --no-deps --no-build-isolation -e /path/to/cohere-draft-head

VLLM_USE_V2_MODEL_RUNNER=1 vllm serve CohereLabs/cohere-transcribe-2.0-vllm \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 \
  --speculative-config '{"method":"cohere_ctc","num_speculative_tokens":16,"speculator_options":{"ckpt_path":"/path/to/conv_2x_l4/best.pt"}}'
```

---

## 6. Reproduction Commands

```bash
# 1. Distill 32k diverse real-human clips + real ESC-50 noise/reverb/telephony on max 2 H100s
modal run modal_pipeline.py --stage distill_diverse --run-id diverse_100h_v1 --distill-batch 40

# 2. Train scaled CTC draft heads (with automatic deduplication & val-leakage removal)
modal run modal_pipeline.py --stage train --run-id diverse_100h_v1 --heads-spec conv_2x,conv_2x_l4,conformer_2x --epochs 15

# 3. Benchmark real speculative decoding across 5 domains on L4, H100, or RTX-PRO-6000
modal run modal_pipeline.py --stage eval --run-id diverse_100h_v1 --gpu L4 --head-name conv_2x_l4 --eval-suite diverse
modal run modal_pipeline.py --stage eval --run-id diverse_100h_v1 --gpu H100 --head-name conv_2x_l4 --eval-suite diverse

# 4. Run 109.8-hour multi-domain B=32 benchmark (2 H100s) & Continuous Batching sweep
modal run modal_pipeline.py --stage bench100h --run-id diverse_100h_v1 --head-name conv_2x_l4
modal run modal_pipeline.py --stage bench_continuous --run-id diverse_100h_v1 --gpu H100 --head-name conv_2x_l4 --batches 32,16,8,4,1

# 5. Run production vLLM V2 continuous-batching sweeps (H100 and L4), 5-domain WER, & P0 audit
modal run modal_vllm_bench.py --gpu H100 --clips-per-domain 80 --max-num-seqs-list 128,64,32 --spec-k-list 16,12 --measure-b1-clips 40
modal run modal_vllm_bench.py --gpu L4 --clips-per-domain 80 --max-num-seqs-list 64,32 --spec-k-list 16 --measure-b1-clips 40
modal run modal_vllm_wer.py --gpu H100 --num-spec-tokens 16 --max-num-seqs 128
modal run modal_p0_audit.py --gpu H100 --num-spec-tokens 16
```
