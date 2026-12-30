# Mistral 5 Nano (NemoChonk 95B-A7B) NVFP4 on One DGX Spark: ~91 tok/s single, ~204 tok/s at 4, 1M context

> **Update, 26 December 2026: please pull and run `./build.sh` again.** Written tokens now use a faster expert router, which cut the time per step by about 2–3% on my [Lean version](https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark#faster-expert-router). Versions from before 25 December had a bug that slightly garbled prompts when `TOPK=adaptive` (the default), and this one fixes it. It also reads prompts faster: about 9% on my [Lean version](https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark), which uses the same engine. It also fixes a bug in Mistral's fork that made the drafter guess worse, first [found and fixed in vLLM by gitbisector](https://github.com/vllm-project/vllm/pull/75718); on Lean that made writing about 3–5% faster ([details](https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark#drafter-fix)). The weights haven't changed. The speed and quality numbers below were measured before these changes. [What went wrong](https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark#prompt-reading)

This is my production setup for [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on one NVIDIA DGX Spark (GB10, sm_121). It uses my NVFP4 checkpoint [sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4) and Mistral's vLLM fork with my patches for sm_121:

- When writing (decode steps of 1–16 tokens), the routed experts run on **my own sparse 4-bit kernel** ([`moe4/`](moe4/)). It skips every weight that would be multiplied by zero, so it's faster and closer to exact than the stock 4-bit kernel. Prompts use FlashInfer's native FP4 kernels.
- Those experts run **at the same time as the rest of their layer**, not after it.
- The BF16 trunk is quantized to NVFP4 at load. Only the output head, the MTP layer and the sparse-attention indexer are FP8.
- The output head is 8-bit and still returns FP32 logits. When decoding, a 2-bit copy screens the vocabulary first and the 8-bit head rescores only the candidates exactly.
- The drafter's own experts run on FlashInfer's b12x kernel.
- The built-in MTP drafter runs at depth 1, scores only the 32K most used tokens and samples its guess.
- FlashInfer's autotuner times its kernel variants at the first start and keeps the fastest.
- The linear-attention (GDP) layers use fused decode and prefill kernels.
- Each token uses 6 to 10 experts instead of always 10: it keeps the fewest that cover 90% of its routing weight.

The full 1,048,576-token context, vision, tool calling and reasoning all work, with 4 concurrent users sharing about 6.3M tokens of KV cache (with `KEEP_ROWS=0`; the new default of 14 uses roughly 2M of that to read prompts faster). It has served my endpoint since 17 December 2026.

Mistral's reference engine supports Hopper (sm_90) and datacenter Blackwell (sm_100/103) only. Its Blackwell MoE kernels, FlashMLA sparse attention and MXFP8 GEMMs don't run on GB10, and several precompiled kernels in its wheel carry CUDA 13.2 PTX that the Spark's driver 580 (CUDA 13.0) refuses.

## Speed

Decode tok/s on one DGX Spark. Prompts: "write a CLI task manager with tests" (code) and "write a 900-word narrative" (prose). Settings: 512 output tokens, temp 0, default reasoning effort (`high`).

- **One user:** decode rate after the first token.
- **4 users:** all tokens from 4 simultaneous requests divided by the batch's wall time.

| Setup | MTP | One user, code / prose | 4 users, code / prose |
| --- | ---: | ---: | ---: |
| FP8 trunk, BF16 head (closest to Mistral's own path) | 0 | 29.9 / 29.9 | 88.9 / 88.7 |
| FP8 trunk, BF16 head | 1 | 36.4 / 35.8 | 100.1 / 100.2 |
| FP8 trunk, BF16 head | 3 | 30.5 / 30.4 | 84.3 / 81.0 |
| FP8 trunk, FP8 head | 1 | 45.8 / 43.8 | 116.2 / 111.7 |
| FP8 trunk, FP8 head | 2 | 45.3 / 40.7 | 112.1 / 101.5 |
| FP8 trunk, FP8 head | 3 | 43.2 / 39.5 | 102.3 / 92.5 |
| Mixed NVFP4/FP8 trunk, FP8 head | 0 | 41.9 / 41.8 | 106.4 / 103.8 |
| Mixed NVFP4/FP8 trunk, FP8 head | 1 | 50.8 / 48.7 | 121.2 / 119.3 |
| Mixed NVFP4/FP8 trunk, FP8 head | 2 | 48.7 / 48.4 | 119.0 / 114.8 |
| + 32K-vocab drafter head | 1 | 54.8 / 52.7 | 129.4 / 126.1 |
| + b12x decode MoE | 1 | 56.4 / 57.1 | 137.2 / 131.4 |
| + 2-bit head screen | 1 | 59.9 / 60.7 | 139.4 / 134.6 |
| + fused GDP kernels | 1 | 63.0 / 63.5 | 154.8 / 146.1 |
| + MTP prefill row skip | 1 | 63.4 / 63.8 | 150.0 / 146.0 |
| + adaptive top-k experts | 1 | 70.8 / 66.3 | 164.7 / 160.1 |
| + last ten blocks to NVFP4 | 1 | 76.1 / 73.3 | 170.3 / 165.1 |
| + autotune and sampled drafts (`SPARSE_EXPERTS=0`) | 1 | 77.1 / 75.0 | 173.2 / 169.8 |
| + my sparse 4-bit experts (`OVERLAP=0`) | 1 | 87.2 / 86.3 | 200.5 / 194.7 |
| **+ experts beside the rest of the layer (default)** | **1** | **91.9 / 91.6** | **204.0 / 204.6** |

The "+ 32K-vocab drafter head" to "+ 2-bit head screen" rows were measured on 18 December 2026, each against a fresh run of the row above. The next three rows were measured on 19 December 2026 against a same-session baseline of 60.9 / 58.7 and 138.5 / 136.1. The "+ last ten blocks" row was measured on 20 December 2026 against a same-day baseline of 71.1 / 66.8 and 163.7 / 162.1. The autotune row is the mean of three runs on 21 December 2026 ([raw](results/bench-default-20261221.jsonl)), and the sparse experts row the mean of three runs on 22 December 2026 ([raw](results/bench-sparse-experts.jsonl)), both on an idle server. The last row is the mean of three runs on 23 December 2026 ([raw](results/bench-expert-overlap.jsonl)) against a same-day baseline of 87.1 / 85.1 and 200.7 / 198.9 ([raw](results/bench-expert-overlap-baseline.jsonl)). The autotune row has no fresh baseline; its same-day comparison is [below](#autotune-and-sampled-drafts). Run-to-run noise is about ±2% at one user, and up to ±4% at 4 users.

**Prefill** (cold, one request): about 4,540 tok/s on a 22K-token prompt with the defaults. Before the sparse experts and 8K prompt chunks it was about 4,140 tok/s on a 24K-token prompt.

Raw results are in [`results/`](results/).

**Decode is memory-bandwidth bound.** At ~273 GB/s, the bytes read per token set the speed. With the checkpoint's BF16 output head, a token reads about 7 GB:

| Part | Share of the bytes read per token |
| --- | --- |
| FP8 trunk | ~4.2 GB |
| BF16 head (262,144 × 3,072) | 1.6 GB |
| 10 of 512 experts × 28 layers, NVFP4 | ~0.95 GB |
| FP32 router | ~0.2 GB |

The 8-bit head is the cheapest win: +25% at one user for almost no quality change.

**MTP depth 1 is the sweet spot on GB10.** Each draft token wakes up to 10 more experts per MoE layer, so deeper drafts cost more to verify than they save.

**After that, the head was the biggest cost.** A profile of one decode step (main model plus MTP verify) showed:

| Part | Share of the step |
| --- | ---: |
| Routed experts | 35% |
| Trunk GEMMs | 21% |
| Output head, main + drafter | 21% |
| Shared and dense FFN | 12% |
| Linear attention | 7% |
| GPU idle | 1% |

The trunk GEMMs already ran at ~82% of bandwidth, and faster small-batch kernels for them gained nothing end to end. So the last three speedups cut bytes instead:

- **32K-vocab drafter head.** The drafter scores only the 32,768 tokens that cover my real traffic; the main model still verifies against the full vocabulary, so the output doesn't change. +10% at one user.
- **b12x decode MoE.** FlashInfer's SM12x static MoE kernel is 11–16% faster than CUTLASS at 1–4 tokens. I added the clamped activation to it ([`scripts/patch-flashinfer-b12x.py`](scripts/patch-flashinfer-b12x.py)); larger batches and prefill stay on CUTLASS. +5%.
- **2-bit head screen.** A 2-bit group-64 copy of the head (~250 MB) scores the whole vocabulary; every token within 10 nats of the best (up to 512) is rescored exactly with the 8-bit head, and the rest are dropped. The head step goes from 3.5 ms to 1.3 ms. +5%.

**The next 16% came from three changes** ([`patches/gdp-adaptive-experts.diff`](patches/gdp-adaptive-experts.diff)):

- **GDP kernels.** Fused Householder and gate kernels for decode, and fewer copies, fused Q/K packing and no forced two-chunk split for prefill, plus cached parser drop info, which cuts time to first token. +3–8% decode, +14% prefill.
- **MTP prefill row skip.** During prefill the drafter only runs its MoE on the rows that produce a draft token. It cut nothing measurable here, but the next row was measured on top of it.
- **Adaptive top-k experts.** Each token keeps at least 6 experts, then as many as needed to reach 90% of its routing weight; layers 0, 1 and 27 keep all 10. +10% at one user.

**Moving the last ten blocks to NVFP4 gave another 7–10% at one user.** I had kept ten blocks in FP8: the first and last two, plus the six with the highest NVFP4 weight error (2, 12, 13, 17, 25, 27). But every block scores between 0.0949 and 0.0959, so that ranking was close to noise. Trunk weights are read once per step however many users there are, so cutting them helps most at one user:

| | One user, code / prose | 4 users, code / prose | 24K prefill |
| --- | ---: | ---: | ---: |
| Ten blocks in FP8 (`TRUNK=mixed`) | 71.1 / 66.8 | 163.7 / 162.1 | 4,049 |
| All in NVFP4 (default) | 76.1 / 73.3 | 170.3 / 165.1 | ~4,140 |

By tensor size I estimate this removes about 0.42 GB of the roughly 4.2 GB read per decode step. MTP acceptance slipped from 63% to about 61%, and the speeds above include that.

I also tried keeping the expert router in BF16 instead of FP32. Its logits never matched the FP32 router exactly, so I dropped it.

### Sparse 4-bit experts

**My own expert kernel adds about 13–16% at both one and 4 users, and the output gets more accurate, not less:**

| Experts when decoding | One user, code / prose | 4 users, code / prose | Output error |
| --- | ---: | ---: | ---: |
| FlashInfer 4-bit (`SPARSE_EXPERTS=0`) | 77.1 / 75.0 | 173.2 / 169.8 | ~10% |
| **My sparse 4-bit kernel** (`OVERLAP=0`) | **87.2 / 86.3** | **200.5 / 194.7** | **0.19%** |

Output error is relative L2 against exact arithmetic on the same 4-bit weights, on real activations recorded from one layer.

- **Skip the zeros.** After Mistral's clamped squared ReLU, 83% of an expert's 4,096 middle activations are exactly zero (average over all 28 layers). Their columns of the second matrix don't matter, so the kernel never reads them. It also skips activations below 0.1% of the largest in their block. That leaves about 14% of the second matrix to read.
- **Smaller scales.** The block scales are powers of two and come in equal pairs, so each pair fits in 4 bits, stored as steps below the row's largest scale.
- **FP16 activations.** The stock kernel rounds activations to 4 bits at both matrices. Mine keeps FP16, which is where the accuracy comes from.
- **One read per expert.** When several tokens pick the same expert, its weights are read once for up to 4 of them.

Together an expert costs about 1.9 MB of reads instead of 3.54 MB.

**It doesn't cost chat memory.** Skipping columns needs the second matrix stored by column, while the prompt kernel needs it by row. Keeping both would take 21 GiB more, so only the column copy stays, and the row version is rebuilt on the fly for the experts a prompt uses. The weights take about 61 GiB. Prompts are read in chunks of 8,192 tokens, so the rebuild happens less often. Since 25 December, 14 of the 28 layers keep both copies, because it makes prompts about 5% faster. `KEEP_ROWS=0` goes back to one copy.

At load, every layer is compared with FlashInfer's kernel, and the rebuilt weights must match the originals bit for bit, or the server refuses to start.

### Experts beside the rest of the layer

**Running the experts at the same time as the rest of their layer adds 5–8% at one user and 2–3% at 4** (23 December 2026, mean of three runs each, tok/s):

| | One user, code / prose | 4 users, code / prose | 22K prefill |
| --- | ---: | ---: | ---: |
| One after the other (`OVERLAP=0`) | 87.1 / 85.1 | 200.7 / 198.9 | ~4,540 (22 December) |
| **Side by side (default)** | **91.9 / 91.6** | **204.0 / 204.6** | ~4,500 |

The 4-user gain is within run-to-run noise.

- **Why it's possible.** In Mistral 5 the routed experts read the layer's input, not the attention output, so they don't have to wait for it.
- **What was missing.** Mistral's engine has this mode, but turns it on only for its datacenter expert kernels. [`patches/expert-overlap.diff`](patches/expert-overlap.diff) lets my sparse kernel use it: the experts start on a second CUDA stream, and the layer waits for them at the end.
- **Decoding only.** Prompts run one after the other as before, because FlashInfer's CUTLASS experts would slow the rest of the layer down.
- **Same math.** Only the order of the work changes. My 488-question eval scores 485 with it, against 486 before.

### Autotune and sampled drafts

**Together they add a few percent more** (21 December 2026, mean of two runs each, tok/s):

| | Temp | One user, code / prose | 4 users, code / prose |
| --- | ---: | ---: | ---: |
| Before | 0 | 75.0 / 72.5 | 173.4 / 170.1 |
| + autotune | 0 | 75.7 / 74.8 | 177.2 / 173.3 |
| **+ sampled drafts** | 0 | 79.2 / 74.7 | 174.9 / 170.5 |
| Before | 0.6 | 64.6 / 64.6 | 162.8 / 157.8 |
| + autotune | 0.6 | 68.5 / 64.5 | 162.2 / 160.9 |
| **+ sampled drafts** | 0.6 | 67.7 / 67.0 | 168.8 / 165.7 |

These gains are close to the noise: single runs of the same setup differed by up to about 9%, and a later single run of the default at temp 0.6 gave 70.0 / 68.3 and 166.3 / 161.1. These runs use different prompts from the main speed table, so compare them only with each other. They also predate the sparse experts and the side-by-side mode. Raw runs: [`results/bench-autotune-probabilistic.jsonl`](results/bench-autotune-probabilistic.jsonl).

- **Autotune.** Mistral's fork turns FlashInfer's autotuner off for this model, because tuned MoE kernels can deadlock when the experts run beside other work on part of the GPU. The only experts I run beside other work are my own sparse kernel, not FlashInfer's, and I saw no hangs. It matters more now that all 200 trunk linears run on FlashInfer's FP4 kernels.
- **Sampled drafts.** By default vLLM's drafter always proposes its top token. Sampling the proposal from the drafter's own distribution raised acceptance at temp 0.6 from 57% to 61%. At temp 0 both draft the same way, and greedy drafting was 1–2% faster at 4 users, so use `DRAFT_SAMPLING=greedy` if you only run at 0. I haven't measured Mistral's recommended temp 1.0.

## Quality

**With the defaults, on my live server:**

| Check | Score |
| --- | ---: |
| 488-question eval (arithmetic, code run against tests, tool calls, 16K-token needles) | 485 / 488 |
| Tool calls and JSON (before the side-by-side mode) | 64 / 64 |
| Code tasks (before the side-by-side mode) | 39 / 40 |

The three eval misses are one arithmetic question and two code tasks; before the side-by-side mode it was 486, with one code miss. I haven't rerun the KL check with the sparse kernel or tested it in long agent sessions.

**Everything below was measured before the sparse experts, with FlashInfer's 4-bit kernels.** The checks below use teacher-forced logits over the full 262,144-token vocabulary, on 2,048 held-out positions (4 technical prose excerpts and 4 code excerpts). KL is forward KL from the BF16-trunk reference, in nats per token.

| Trunk / head | Perplexity | KL vs BF16 |
| --- | ---: | ---: |
| BF16 / BF16 | 4.1409 | 0 |
| FP8 / BF16 | 4.1875 | 0.0285 |
| FP8 / FP8 | 4.1970 | 0.0290 |
| Mixed NVFP4/FP8 / FP8 | 4.3037 | 0.0659 |

The rows above were measured on 17 December, before the later speedups. The same check on 20 December, with all of them on:

| Trunk / head | Perplexity | KL vs BF16 |
| --- | ---: | ---: |
| Mixed NVFP4/FP8 / FP8 (`TRUNK=mixed`) | 4.3597 | 0.0706 |
| **NVFP4 / FP8 (default trunk)** | **4.3477** | **0.0888** |

**The all-NVFP4 trunk drifts further from BF16: KL rises by about a quarter, while perplexity stays the same.** On my 488-question eval it scores 485, against 486 with the mixed trunk; the one new miss is an arithmetic question. My four nested and multi-argument tool-call tests gave the same calls as before. For less drift, use `TRUNK=mixed` (the previous default), or `TRUNK=fp8` to keep every trunk linear at FP8.

**The drafter vocabulary and the head screen don't change the output.** Greedy output was identical token for token on my 5 check prompts with each one on. Over 2,052 audited decode positions, the screen never missed the top token or any token that `min_p 0.005` would keep, and the rescored logits matched the full head exactly. Prefill and requests for logprobs use the full head.

**Sampled drafts don't skew the output.** Rejection sampling corrects for the drafter. I checked the sampler with synthetic logits at temp 0.3 and 0.6, including tokens the reduced drafter vocabulary can't propose: over 65,536 draws the output matched the target distribution within sampling noise. I haven't compared live sampled text with it on and off. With autotune and sampled drafts on, my eval scores 487/488 (it runs at temp 0), against 486 the same day without them.

**Adaptive top-k does change the output**, because dropped experts no longer contribute. My functional eval scored 486/488 with it, the same as without it. Set `TOPK=full` to keep all 10 experts. The GDP kernels and the row skip are exact rewrites of the same math.

**The b12x MoE changes rounding only.** Against CUTLASS on real expert weights it differs by 0.27–0.28% relative L2, the NVFP4 noise level. Greedy output drifts after 12–30 tokens, as it does when MTP is simply switched off. On my 488-question eval (arithmetic with and without reasoning, code run against tests, tool calls, 16K-token needles), the setup with the drafter vocabulary, b12x and the head screen scored 486/488, against 485/488 before those three changes.

The reference above already uses my NVFP4 experts with 4-bit activations, so these numbers measure the trunk and head changes only, not the distance to Mistral's stock MXFP4 path.

**Functional checks**, through my endpoint at 1M context, all pass:
- math, code, tool calls (including forced and agent-style), images, streaming;
- a 60,034-token needle lookup.

## What changed and why

| Component | On GB10 here | Why |
| --- | --- | --- |
| Routed experts | My NVFP4 repack, FlashInfer CUTLASS NVFP4 fused MoE (W4A4) built for `sm_121a` | The fork's MXFP4 paths are SM100 CuTe-DSL or Hopper Humming. GB10 has native FP4. |
| Expert activation | Mistral's clamped squared ReLU, `relu(L·tanh(x/L))²`, added to FlashInfer's SM12x NVFP4 path ([`scripts/patch-flashinfer.py`](scripts/patch-flashinfer.py)) | FlashInfer only had it for SM10x. Plain ReLU² would change the model. |
| Trunk linears | 200 projections in NVFP4 W4A4 (FlashInfer CUTLASS), quantized at load from the BF16 checkpoint | The sparse-attention indexer stays FP8 per-channel (CUTLASS). Activation scales: [`tuning/fp4-modules.json`](tuning/fp4-modules.json). The previous 152-projection list, with ten blocks in FP8, is [`tuning/fp4-modules-mixed.json`](tuning/fp4-modules-mixed.json). |
| Output head | FP8 per-channel. The GEMM outputs BF16, which is cast to FP32 before the logits processor. | The model uses FP32 logits (`unemb_logits_in_fp32`), and vLLM refused any quantized head with a different head dtype. |
| MTP | Depth 1. The drafter's linears are FP8; its head is a 32,768-row slice of the FP8 head ([`tuning/draft-vocab-32768.json`](tuning/draft-vocab-32768.json)). | A separate low-bit draft head hit the same CUDA 13.2 PTX problem in Marlin. Slicing needs no new kernel. |
| Decode MoE | My sparse 4-bit kernel for 1–16 tokens ([`moe4/`](moe4/)), CUTLASS above that. The drafter, and `SPARSE_EXPERTS=0`, use the b12x static kernel with the clamped activation. | About half the expert bytes per token. CUTLASS's grouped GEMM is built for large batches. |
| Head screen | 2-bit group-64 copy (register-only FP16 dequant, no lookup table), margin 10 nats, cap 512, exact FP8 rescore ([`q2head/`](q2head/)) | The head was a fifth of every decode step. |
| Sparse attention (DSA) | The fork's Triton sparse-MQA path, FP8 KV (`fp8_ds_mla`) | FlashMLA's SM100 kernels need tcgen05. |
| Linear attention (GDP) | The fork's non-SM100 FLA/Triton path with fused decode and prefill kernels | |
| Routed expert count | 6–10 per token (90% routing mass), all 10 in layers 0, 1, 27 and the MTP layer | Fewer expert weights read per token. |
| Vision encoder | `--mm-encoder-attn-backend TORCH_SDPA` | The wheel's FlashAttention has only CUDA 13.2 PTX, so it fails with `cudaErrorUnsupportedPtxVersion` on driver 580. |
| Weight loading | The NVFP4 expert scales are tagged for the fork's legacy MoE loader | Without that, loading stops with `quant method must be one of [...]`. |

My engine changes are one diff against the fork: [`patches/nemochonk-sm121.diff`](patches/nemochonk-sm121.diff), 11 files, +423 lines. The GDP kernels and adaptive top-k are a second: [`patches/gdp-adaptive-experts.diff`](patches/gdp-adaptive-experts.diff), 17 files. The drafter fix is [`patches/drafter-shortcut.diff`](patches/drafter-shortcut.diff). The prompt fix is [`patches/prompt-reading.diff`](patches/prompt-reading.diff). The hook for my sparse experts is a third, small one: [`patches/sparse-experts.diff`](patches/sparse-experts.diff), and running them beside the rest of the layer is a fourth: [`patches/expert-overlap.diff`](patches/expert-overlap.diff). The head screen is a small package in [`q2head/`](q2head/).

## Install

You need a DGX Spark with Docker and the NVIDIA runtime, plus about 70 GB for the weights and about 50 GB for the image.

```bash
git clone https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark.git
cd Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark
hf download sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4 --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4
./build.sh      # clones Mistral's fork at the pinned commit, applies the patches, builds the image (~20-30 min)
./start.sh      # port 8000 on localhost, model name "nemochonk"
```

Updating from an earlier version of this recipe? `git pull`, run `./build.sh` again, remove the old container and run `./start.sh`.

`build.sh` starts from the public `lmsysorg/sglang` arm64 image, pinned by digest, for its CUDA 13.0 toolkit and Python environment. On top of it, it:

- installs PyTorch 2.14.0+cu132 and the fork's requirements;
- installs the aarch64 vLLM wheel pinned by Mistral's model card (`5443de9e`);
- applies the four diffs to the fork, then lays its sources over the wheel;
- patches FlashInfer 0.7.6.post1 and prebuilds its fused-MoE module for `sm_121a`;
- adds the clamped activation to FlashInfer's b12x kernel and compiles the head-screen kernel;
- compiles my sparse expert kernel.

The first `start.sh` builds the 2-bit head screen from the checkpoint into `./state` (once, about a minute). The first server start then takes about 5–10 minutes: about 75 s to load weights, plus JIT, about a minute of autotuning and CUDA graph capture. The tuning results are saved in `./state/autotune` and reused on later starts. The weights take about 61 GiB. At `MEMORY=0.83`, the KV pool holds about 6.3M tokens, which is about six full 1M-token requests.

**The default leaves about 13 GB of the Spark's memory free.** Lower `MEMORY` if you run anything else heavy on it. The loader caps PyTorch slightly above `MEMORY` (`NEMO_MEMORY_CAP`), so a shortage should stop the server rather than the machine.

`start.sh` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Without it, long prompts fragment PyTorch's allocator: in my test one 96K-token prompt left about 17 GB of unified memory held outside the `MEMORY` budget until restart. With it, the same prompt adds about 0.5 GB, and prefill and decode speed are unchanged.

### Settings (`start.sh`)

| Variable | Default | |
| --- | --- | --- |
| `SPARSE_EXPERTS` | `1` | my sparse 4-bit kernel for decode steps of 1–16 tokens, `0` = FlashInfer's kernels |
| `OVERLAP` | `1` | runs the sparse experts beside the rest of the layer when decoding (needs `SPARSE_EXPERTS=1`), `0` = one after the other |
| `KEEP_ROWS` | `14` | expert layers (0–28) kept ready for prompts, about 0.8 GB each; `0` = more chat cache, slower prompts |
| `TRUNK` | `nvfp4` | `mixed` = ten blocks stay FP8 (about 7–9% slower at one user, less drift), `fp8` = every trunk linear FP8 (slowest, closest to the original) |
| `FP8_HEAD` | `1` | `0` = BF16 head |
| `Q2_HEAD` | `1` | 2-bit head screen when decoding (needs `FP8_HEAD=1`), `0` = full head every step |
| `B12X` | `1` | b12x MoE for the drafter, and for all small steps with `SPARSE_EXPERTS=0`; `0` = CUTLASS everywhere |
| `MTP` | `1` | draft tokens per step, `0` = off |
| `DRAFT_VOCAB` | `1` | drafter scores the 32K most used tokens, `0` = full vocabulary |
| `DRAFT_SAMPLING` | `probabilistic` | the drafter samples its token, `greedy` = always its top token |
| `AUTOTUNE` | `1` | time FlashInfer's kernel variants once and keep the fastest, `0` = the fork's fixed choices |
| `GDP_FAST` | `1` | fused GDP kernels, parser cache and MTP prefill row skip, `0` = fork defaults |
| `TOPK` | `adaptive` | 6–10 experts per token, `full` = always 10 (exact model routing) |
| `STATE_DIR` | `./state` | where the head screen and autotune results are kept |
| `CONTEXT` | `1048576` | |
| `MEMORY` | `0.83` | vLLM `--gpu-memory-utilization` |
| `PREFILL_CHUNK` | `8192` | prompt tokens per step; smaller chunks make long prompts slower |
| `SEQS` | `4` | concurrent requests |
| `SERVED_MODEL_NAME` | `nemochonk` | model name passed to `--served-model-name` |
| `HOST` | `127.0.0.1` | interface for the published port; `0.0.0.0` exposes all interfaces; vLLM keeps `--host 0.0.0.0` inside the container for Docker forwarding |
| `PORT` | `8000` | host port published on `$HOST`; the container server remains on 8000 |
| `NAME` | `nemochonk` | Docker container name; use `SERVED_MODEL_NAME` to change the API model name |
| `MODEL_DIR` | `$HOME/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4` | local checkpoint directory mounted read-only as `/model` |
| `IMAGE` | `nemochonk-spark:nvfp4` | Docker image used for serving |

Check the server with `NANO_URL=http://127.0.0.1:8000 python3 eval/checks.py smoke`, which runs math, code, a tool call and an image. Benchmark it with `python3 eval/checks.py bench > out.jsonl && python3 eval/benchsum.py out.jsonl`.

## Using it

The API is OpenAI-compatible. Mistral recommends `temperature 1.0`, `top_p 1.0`, `min_p 0.005`. Through the Mistral tokenizer path:

- `reasoning_effort` accepts only `low`, `high` and `max`;
- `chat_template_kwargs` is rejected (HTTP 400);
- **reasoning can't be switched off**: `low` is the shortest, and it still returns a brief reasoning block.

If your clients were written for Qwen-style servers (`enable_thinking`, `medium`/`xhigh`), translate those requests in front of the server. My proxy maps "thinking off" to `low`, `medium` to `high` and `xhigh` to `max`, and drops `chat_template_kwargs`.

`start.sh` passes `--enable-prompt-tokens-details`, so `usage.prompt_tokens_details.cached_tokens` shows prefix-cache hits (clients like pi otherwise always show 0 cached).

### Agent clients

- **Strip replayed thinking.** Hermes replays earlier thinking as both `reasoning` and `reasoning_content`, and vLLM's Mistral path renders either one into the prompt. That bloats the prompt and caused occasional loops for me. My proxy deletes `reasoning`, `reasoning_content` and `reasoning_details` from incoming messages.
- **Match effort to the turn.** Most agent output was thinking (64% in my pi sessions). My proxy sends `high` when the last message is from the user and `low` when it's a tool result, unless the client sets an effort itself.
- **Break repeated tool calls.** When a client makes the same call and gets the same result 4 times in a row, my proxy adds a short note to the newest result telling the model to try something else. The note gets firmer at 7, and at 10 the proxy turns tools off for that request.
- **`thinking_token_budget` is accepted but ignored** on this build. To cap thinking, I stop the stream after about 3K reasoning tokens and resend with the partial thinking as a final assistant message (`{"role":"assistant","content":"","reasoning":"..."}`) plus `"continue_final_message": true, "add_generation_prompt": false`. The model then answers or calls the tool straight away.

## Known limits

- **It's a preview model on a day-one engine fork.** Expect the fork to move.
- **Prompts still run the experts with 4-bit activations (W4A4) and a fixed global scale of 1.0.** The trunk's NVFP4 activation scales come from two short calibration prompts. Both are places where quality could still be won back.
- **Full-length 1M prompts haven't been sent.** The engine boots and answers at a 1M limit, and the longest prompt I tested is 60K tokens.
- **Startup logs warn that FlashInfer's cubin and JIT-cache packages (0.7.4) don't match FlashInfer 0.7.6.post1.** That's expected: kernels JIT-compile on first use.
- **The license has a commercial condition.** Mistral 5 Nano is under the Mistral 5 Ecosystem Open-Weight License. "Model as a Service" use and organizations above $1B revenue need a separate agreement with Mistral.

## Credits

- [Mistral AI](https://mistral.ai), with NVIDIA, for Mistral 5 Nano and the [NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Apache-2.0).
- [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (CUTLASS NVFP4 GEMM and fused MoE), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), [Triton](https://github.com/triton-lang/triton).
- The 8-bit-head and MTP-depth lessons come from my earlier [Qwen3.8 Flash-Next](https://github.com/sojufx/sojufx-Qwen3.8-Flash-Next) and [Qwen4](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe) recipes.

My patches and scripts are Apache-2.0 ([`LICENSE`](LICENSE)). Third-party notices are in [`NOTICE`](NOTICE). This repo contains no weights.
