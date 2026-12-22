# Mistral 5 Nano (NemoChonk 95B-A7B) NVFP4 on One DGX Spark: ~90 tok/s single, ~220 tok/s at 4, 1M context

This is my production setup for [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on one NVIDIA DGX Spark (GB10, sm_121). It uses my NVFP4 checkpoint [sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4) and Mistral's vLLM fork with my patches for sm_121:

- When writing (decode steps of 1–8 tokens), the routed experts run in 2.25-bit with [andginja's](https://github.com/andginja/spark.cu) weights and kernels. Prompts and the drafter use my 4-bit NVFP4 experts on FlashInfer's native FP4 kernels.
- The BF16 trunk is quantized to NVFP4 at load. Only the output head, the MTP layer and the sparse-attention indexer are FP8.
- The output head is 8-bit and still returns FP32 logits. When decoding, a 2-bit copy screens the vocabulary first and the 8-bit head rescores only the candidates exactly.
- The drafter's own experts run on FlashInfer's b12x kernel.
- The built-in MTP drafter runs at depth 1, scores only the 32K most used tokens and samples its guess.
- FlashInfer's autotuner times its kernel variants at the first start and keeps the fastest.
- The linear-attention (GDP) layers use [Florian's](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview) fused decode and prefill kernels.
- Each token uses 6 to 10 experts instead of always 10: it keeps the fewest that cover 90% of its routing weight (Florian's adaptive top-k).

The full 1,048,576-token context, vision, tool calling and reasoning all work, with 4 concurrent users sharing about 1.1M tokens of KV cache. It has served my endpoint since 17 December 2026.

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
| + Florian's GDP kernels | 1 | 63.0 / 63.5 | 154.8 / 146.1 |
| + MTP prefill row skip | 1 | 63.4 / 63.8 | 150.0 / 146.0 |
| + adaptive top-k experts | 1 | 70.8 / 66.3 | 164.7 / 160.1 |
| + last ten blocks to NVFP4 | 1 | 76.1 / 73.3 | 170.3 / 165.1 |
| + autotune and sampled drafts (`EXPERTS=4`) | 1 | 77.1 / 75.0 | 173.2 / 169.8 |
| **+ 2.25-bit experts for decode (default)** | **1** | **89.0 / 87.1** | **221.0 / 212.2** |

The "+ 32K-vocab drafter head" to "+ 2-bit head screen" rows were measured on 18 December 2026, each against a fresh run of the row above. The next three rows were measured on 19 December 2026 against a same-session baseline of 60.9 / 58.7 and 138.5 / 136.1. The "+ last ten blocks" row was measured on 20 December 2026 against a same-day baseline of 71.1 / 66.8 and 163.7 / 162.1. The last two rows are each the mean of three runs on 21 December 2026 on my live server while it was idle (raw: [4-bit](results/bench-default-20261221.jsonl), [2.25-bit](results/bench-w225.jsonl)). The autotune row has no fresh baseline; its same-day comparison is [below](#autotune-and-sampled-drafts). Run-to-run noise is about ±2% at one user, and up to ±4% at 4 users.

**Prefill** (cold, one request): about 4,140 tok/s on a 24K-token prompt with 4-bit experts, up from 3,348 tok/s before the GDP kernels. I didn't re-measure it with the 2.25-bit experts, but prompts still run on the 4-bit ones.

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

**Florian's work gave the next 16%.** [0x666c6f/Mistral5-NemoChonk-Preview](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview) optimizes the same Mistral fork on GB10 from the stock MXFP4 checkpoint. Because the engine is the same, I ported three of his changes onto my NVFP4 setup ([`patches/florian-ports.diff`](patches/florian-ports.diff)):

- **GDP kernels.** Fused Householder and gate kernels for decode, and fewer copies, fused Q/K packing and no forced two-chunk split for prefill. Also his cached Tekken parser drop info, which cuts time to first token. +3–8% decode, +14% prefill.
- **MTP prefill row skip (his L2).** During prefill the drafter only runs its MoE on the rows that produce a draft token. It cut nothing measurable here: one user was within noise and the 4-user code run came out 3% lower. I kept it because the next row was measured on top of it.
- **Adaptive top-k experts (his L8).** Each token keeps at least 6 experts, then as many as needed to reach 90% of its routing weight; layers 0, 1 and 27 keep all 10. My b12x and CUTLASS kernels can't skip a slot, so a dropped slot points at that token's top expert with weight 0: no extra expert weights are read and the slot adds exactly zero. +10% at one user.

His 3-bit experts (L6) need the Humming kernels, which this setup doesn't use. His sparse W2 read (L7) didn't pay here: only about half of my NVFP4 expert activations are exactly zero, against 88% in his measurements, and my port gave wrong answers, so I dropped it.

**Moving the last ten blocks to NVFP4 gave another 7–10% at one user.** I had kept ten blocks in FP8: the first and last two, plus the six with the highest NVFP4 weight error (2, 12, 13, 17, 25, 27). But every block scores between 0.0949 and 0.0959, so that ranking was close to noise. Trunk weights are read once per step however many users there are, so cutting them helps most at one user:

| | One user, code / prose | 4 users, code / prose | 24K prefill |
| --- | ---: | ---: | ---: |
| Ten blocks in FP8 (`TRUNK=mixed`) | 71.1 / 66.8 | 163.7 / 162.1 | 4,049 |
| All in NVFP4 (default) | 76.1 / 73.3 | 170.3 / 165.1 | ~4,140 |

By tensor size I estimate this removes about 0.42 GB of the roughly 4.2 GB read per decode step. MTP acceptance slipped from 63% to about 61%, and the speeds above include that.

I also tried keeping the expert router in BF16 instead of FP32. Its logits never matched the FP32 router exactly, so I dropped it.

### 2.25-bit experts for decode

**This is the biggest single gain since the 8-bit head: about +15% at one user and +25% or more at 4** (21 December 2026, mean of three runs each, tok/s):

| Experts when decoding | One user, code / prose | 4 users, code / prose | KV cache |
| --- | ---: | ---: | ---: |
| 4-bit (`EXPERTS=4`, `MEMORY=0.80`) | 77.1 / 75.0 | 173.2 / 169.8 | ~6.1M tokens |
| **2.25-bit (default, `MEMORY=0.76`)** | **89.0 / 87.1** | **221.0 / 212.2** | **~1.1M tokens** |

Decode speed is set by the bytes read per token, and a 2.25-bit expert is half the size of my NVFP4 one (1.77 MB against 3.54 MB). The weights and kernels are [andginja's](https://github.com/andginja/spark.cu), from their own C++ engine for this model. I call their kernels from vLLM ([`w225/`](w225/), [`patches/w225.diff`](patches/w225.diff)) for steps of 1–8 tokens. Larger batches, prompts and the drafter's own MoE layer keep my 4-bit experts.

**The cost is memory.** Both copies of the experts stay loaded, so the weights take 82 GiB instead of about 59. One request can still use the full 1M context, but all users now share about 1.1M tokens. If you serve several very long contexts at once, use `EXPERTS=4`.

At load, each layer's 2.25-bit output is compared with its 4-bit output on random inputs, and the server refuses to start if they don't match.

**Two draft tokens still don't pay.** Cheaper experts should make deeper drafting cheaper, so I tried again:

| Drafting, with 2.25-bit experts | One user, code / prose | 4 users, code / prose |
| --- | ---: | ---: |
| **1 token (default)** | 89.0 / 87.1 | **221.0 / 212.2** |
| 2 tokens ([raw](results/bench-w225-mtp2.jsonl)) | 93.2 / 91.2 | 186.5 / 181.8 |
| 2 tokens for one user, 1 when busier ([raw](results/bench-w225-mtp2-one-user-only.jsonl)) | 92.7 / 90.0 | 210.6 / 206.3 |

The 2-token row averages the last two of three runs, because the first was much slower. The second token was accepted only about 30% of the time, against about 60% for the first.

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

These gains are close to the noise: single runs of the same setup differed by up to about 9%, and a later single run of the default at temp 0.6 gave 70.0 / 68.3 and 166.3 / 161.1. These runs use different prompts from the main speed table, so compare them only with each other. They also predate the 2.25-bit experts. Raw runs: [`results/bench-autotune-probabilistic.jsonl`](results/bench-autotune-probabilistic.jsonl).

- **Autotune.** Mistral's fork turns FlashInfer's autotuner off for this model, because tuned MoE kernels can deadlock when the experts run beside other work on part of the GPU. This setup doesn't use that mode, and I saw no hangs. It matters more now that all 200 trunk linears run on FlashInfer's FP4 kernels.
- **Sampled drafts.** By default vLLM's drafter always proposes its top token. Sampling the proposal from the drafter's own distribution raised acceptance at temp 0.6 from 57% to 61%. At temp 0 both draft the same way, and greedy drafting was 1–2% faster at 4 users, so use `DRAFT_SAMPLING=greedy` if you only run at 0. I haven't measured Mistral's recommended temp 1.0.

The idea to try both came from [myllmbox's two-Spark recipe](https://github.com/myllmbox/NemoChonk-Nano-95B-A7B-cluster-recipe).

## Quality

**The 2.25-bit experts have had lighter testing than the rest of this setup.** They passed everything I ran:

- 64/64 tool-call and JSON checks, 60/60 further tool calls, 40/40 code tasks and 5/5 needle lookups;
- five longer coding and reasoning tasks, with full marks, the same as with 4-bit experts.

One warning sign: 1 of 6 agent runs got stuck repeating the same tool call, against 0 of 8 with 4-bit experts. That's too few runs to say whether the 2.25-bit experts cause it, but my proxy now guards against it (see [Agent clients](#agent-clients)). I haven't run the KL check, my 488-question eval or MMLU-Pro on them. For the best-tested setup, use `EXPERTS=4`.

**Everything below was measured with 4-bit experts.** The checks below use teacher-forced logits over the full 262,144-token vocabulary, on 2,048 held-out positions (4 technical prose excerpts and 4 code excerpts). KL is forward KL from the BF16-trunk reference, in nats per token.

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
| **NVFP4 / FP8 (`EXPERTS=4`)** | **4.3477** | **0.0888** |

**The all-NVFP4 trunk drifts further from BF16: KL rises by about a quarter, while perplexity stays the same.** On my 488-question eval it scores 485, against 486 with the mixed trunk; the one new miss is an arithmetic question. My four nested and multi-argument tool-call tests gave the same calls as before. For less drift, use `TRUNK=mixed` (the previous default), or `TRUNK=fp8` to keep every trunk linear at FP8.

**The drafter vocabulary and the head screen don't change the output.** Greedy output was identical token for token on my 5 check prompts with each one on. Over 2,052 audited decode positions, the screen never missed the top token or any token that `min_p 0.005` would keep, and the rescored logits matched the full head exactly. Prefill and requests for logprobs use the full head.

**Sampled drafts don't skew the output.** Rejection sampling corrects for the drafter. I checked the sampler with synthetic logits at temp 0.3 and 0.6, including tokens the reduced drafter vocabulary can't propose: over 65,536 draws the output matched the target distribution within sampling noise. I haven't compared live sampled text with it on and off. With autotune and sampled drafts on, my eval scores 487/488 (it runs at temp 0), against 486 the same day without them.

**Adaptive top-k does change the output**, because dropped experts no longer contribute. My functional eval scored 486/488 with it, the same as without it. Set `TOPK=full` to keep all 10 experts. The GDP kernels and the row skip are exact rewrites of the same math.

**The b12x MoE changes rounding only.** Against CUTLASS on real expert weights it differs by 0.27–0.28% relative L2, the NVFP4 noise level. Greedy output drifts after 12–30 tokens, as it does when MTP is simply switched off. On my 488-question eval (arithmetic with and without reasoning, code run against tests, tool calls, 16K-token needles), the setup with the drafter vocabulary, b12x and the head screen scored 486/488, against 485/488 before those three changes.

The reference above already uses my NVFP4 experts with 4-bit activations, so these numbers measure the trunk and head changes only, not the distance to Mistral's stock MXFP4 path.

**Functional checks** with 4-bit experts, through my endpoint at 1M context, all pass:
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
| Decode MoE | andginja's 2.25-bit experts and kernels for 1–8 tokens, CUTLASS above that. The drafter, and `EXPERTS=4`, use the b12x static kernel with the clamped activation. | Half the expert bytes per token. CUTLASS's grouped GEMM is built for large batches. |
| Head screen | 2-bit group-64 copy (register-only FP16 dequant, no lookup table), margin 10 nats, cap 512, exact FP8 rescore ([`q2head/`](q2head/)) | The head was a fifth of every decode step. |
| Sparse attention (DSA) | The fork's Triton sparse-MQA path, FP8 KV (`fp8_ds_mla`) | FlashMLA's SM100 kernels need tcgen05. |
| Linear attention (GDP) | The fork's non-SM100 FLA/Triton path with Florian's fused decode and prefill kernels | |
| Routed expert count | 6–10 per token (90% routing mass), all 10 in layers 0, 1, 27 and the MTP layer | Fewer expert weights read per token. |
| Vision encoder | `--mm-encoder-attn-backend TORCH_SDPA` | The wheel's FlashAttention has only CUDA 13.2 PTX, so it fails with `cudaErrorUnsupportedPtxVersion` on driver 580. |
| Weight loading | The NVFP4 expert scales are tagged for the fork's legacy MoE loader | Without that, loading stops with `quant method must be one of [...]`. |

My engine changes are one diff against the fork: [`patches/nemochonk-sm121.diff`](patches/nemochonk-sm121.diff), 11 files, +423 lines. Florian's ported changes, plus my adaptive top-k slot remap and a GDP metadata field his kernels expect, are a second diff applied on top: [`patches/florian-ports.diff`](patches/florian-ports.diff), 17 files. The 2.25-bit hook is a third, small one: [`patches/w225.diff`](patches/w225.diff). The head screen is a small package in [`q2head/`](q2head/).

## Install

You need a DGX Spark with Docker and the NVIDIA runtime, plus about 95 GB for the weights and about 50 GB for the image.

```bash
git clone https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark.git
cd Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark
hf download sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4 --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4
hf download andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw moe_wht64_ldlq_225.bin --local-dir ~/models   # 25 GB, not needed with EXPERTS=4
./build.sh      # clones Mistral's fork at the pinned commit, applies the patches, builds the image (~20-30 min)
./start.sh      # port 8000 on localhost, model name "nemochonk"
```

Updating from an earlier version of this recipe? `git pull`, download the 2.25-bit weights, run `./build.sh` again, remove the old container and run `./start.sh`.

`build.sh` starts from the public `lmsysorg/sglang` arm64 image, pinned by digest, for its CUDA 13.0 toolkit and Python environment. On top of it, it:

- installs PyTorch 2.14.0+cu132 and the fork's requirements;
- installs the aarch64 vLLM wheel pinned by Mistral's model card (`5443de9e`);
- applies my diff, the Florian port diff and the 2.25-bit hook to the fork, then lays its sources over the wheel;
- patches FlashInfer 0.7.6.post1 and prebuilds its fused-MoE module for `sm_121a`;
- adds the clamped activation to FlashInfer's b12x kernel and compiles the head-screen kernel;
- downloads andginja's spark.cu at a pinned commit and compiles the 2.25-bit expert kernels.

The first `start.sh` builds the 2-bit head screen from the checkpoint into `./state` (once, about a minute). The first server start then takes about 5–10 minutes: about 100 s to load weights, plus JIT, about a minute of autotuning and CUDA graph capture. The tuning results are saved in `./state/autotune` and reused on later starts. The weights take about 82 GiB. At `MEMORY=0.76`, the KV pool holds about 1.1M tokens, which is one full 1M-token request. With `EXPERTS=4` the weights take about 59 GiB, and at `MEMORY=0.80` the pool holds about 6.1M tokens.

**Be careful raising `MEMORY` with 2.25-bit experts.** One of my early trials ran the whole Spark out of memory at startup. The loader now caps PyTorch at 82% of memory once the experts are loaded (`NEMO_W225_CAP`), so the server should fail on its own instead.

`start.sh` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Without it, long prompts fragment PyTorch's allocator: in my test one 96K-token prompt left about 17 GB of unified memory held outside the `MEMORY` budget until restart. With it, the same prompt adds about 0.5 GB, and prefill and decode speed are unchanged.

### Settings (`start.sh`)

| Variable | Default | |
| --- | --- | --- |
| `EXPERTS` | `2.25` | 2.25-bit experts for decode steps of 1–8 tokens, `4` = 4-bit everywhere (slower, five times the KV cache, better tested) |
| `W225_FILE` | `~/models/moe_wht64_ldlq_225.bin` | the 2.25-bit weights |
| `TRUNK` | `nvfp4` | `mixed` = ten blocks stay FP8 (about 7–9% slower at one user, less drift), `fp8` = every trunk linear FP8 (slowest, closest to the original) |
| `FP8_HEAD` | `1` | `0` = BF16 head |
| `Q2_HEAD` | `1` | 2-bit head screen when decoding (needs `FP8_HEAD=1`), `0` = full head every step |
| `B12X` | `1` | b12x MoE for steps of 1–8 tokens that use 4-bit experts, `0` = CUTLASS everywhere |
| `MTP` | `1` | draft tokens per step, `0` = off |
| `DRAFT_VOCAB` | `1` | drafter scores the 32K most used tokens, `0` = full vocabulary |
| `DRAFT_SAMPLING` | `probabilistic` | the drafter samples its token, `greedy` = always its top token |
| `AUTOTUNE` | `1` | time FlashInfer's kernel variants once and keep the fastest, `0` = the fork's fixed choices |
| `GDP_FAST` | `1` | Florian's GDP kernels, parser cache and MTP prefill row skip, `0` = fork defaults |
| `TOPK` | `adaptive` | 6–10 experts per token, `full` = always 10 (exact model routing) |
| `STATE_DIR` | `./state` | where the head screen and autotune results are kept |
| `CONTEXT` | `1048576` | |
| `MEMORY` | `0.76` (`0.80` with `EXPERTS=4`) | vLLM `--gpu-memory-utilization` |
| `SEQS` | `4` | concurrent requests |
| `PORT` / `NAME` / `MODEL_DIR` / `IMAGE` | | |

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
- **Don't force tool calls.** My proxy used to send `tool_choice: "required"` on every new user message. With the 2.25-bit experts, a plain "hello" then went wrong 12 times out of 12: a pointless command, or endless greetings. With tool choice left on `auto`, all 12 replies were fine. I didn't test this on the 4-bit experts.
- **Break repeated tool calls.** When a client makes the same call and gets the same result 4 times in a row, my proxy adds a short note to the newest result telling the model to try something else. The note gets firmer at 7, and at 10 the proxy turns tools off for that request. Replaying a real loop from the 4th call, the model repeated itself again in 12 of 12 tries without the guard and 3 of 11 with it. It doesn't catch loops that cycle through several different calls.
- **`thinking_token_budget` is accepted but ignored** on this build. To cap thinking, I stop the stream after about 3K reasoning tokens and resend with the partial thinking as a final assistant message (`{"role":"assistant","content":"","reasoning":"..."}`) plus `"continue_final_message": true, "add_generation_prompt": false`. The model then answers or calls the tool straight away.

## Known limits

- **It's a preview model on a day-one engine fork.** Expect the fork to move.
- **The 4-bit experts use 4-bit activations (W4A4) with a fixed global scale of 1.0.** The trunk's NVFP4 activation scales come from two short calibration prompts. Both are places where quality could still be won back.
- **Full-length 1M prompts haven't been sent.** The engine boots and answers at a 1M limit, and the longest prompt I tested is 60K tokens, with the 4-bit experts.
- **Startup logs warn that FlashInfer's cubin and JIT-cache packages (0.7.4) don't match FlashInfer 0.7.6.post1.** That's expected: kernels JIT-compile on first use.
- **The license has a commercial condition.** Mistral 5 Nano is under the Mistral 5 Ecosystem Open-Weight License. "Model as a Service" use and organizations above $1B revenue need a separate agreement with Mistral.

## Credits

- [Mistral AI](https://mistral.ai), with NVIDIA, for Mistral 5 Nano and the [NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Apache-2.0).
- [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (CUTLASS NVFP4 GEMM and fused MoE), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), [Triton](https://github.com/triton-lang/triton).
- [Florian (0x666c6f)](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview) for the GDP decode/prefill kernels, the parser cache, the MTP prefill row skip and the adaptive top-k routing ported here (Apache-2.0). His repo is the best map of what's fast on GB10 for this model.
- [andginja](https://github.com/andginja) for the [2.25-bit expert weights](https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw) (Mistral 5 Ecosystem Open-Weight License) and the [spark.cu](https://github.com/andginja/spark.cu) kernels that run them (MIT).
- [myllmbox](https://github.com/myllmbox/NemoChonk-Nano-95B-A7B-cluster-recipe) for running this model with FlashInfer autotune and probabilistic drafting, which is where I got the idea.
- The 2-bit head screen follows the screen-and-rescore idea in [ZackO2o/NemoChonk-Nano-95B-DGXSpark](https://github.com/ZackO2o/NemoChonk-Nano-95B-DGXSpark) (patch 31), reimplemented for vLLM. The reduced-vocab drafter head follows FR-Spec (frequency-ranked speculative sampling).
- The 8-bit-head and MTP-depth lessons come from my earlier [Qwen3.8 Flash-Next](https://github.com/sojufx/sojufx-Qwen3.8-Flash-Next) and [Qwen4](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe) recipes.

My patches and scripts are Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). This repo contains no weights.
