#!/usr/bin/env bash
# Serves Mistral 5 Nano from my NVFP4-expert checkpoint on one DGX Spark.
# Defaults = my production setup: my sparse 4-bit expert kernel running beside the rest of the layer, NVFP4 trunk, FP8 output head with 2-bit screen, b12x decode MoE,
# FlashInfer autotune, MTP depth 1 with a 32K-vocab drafter head and sampled drafts, fused GDP kernels and adaptive top-k experts, 1M context, 4 users.
set -euo pipefail
cd "$(dirname "$0")"
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4}
STATE_DIR=${STATE_DIR:-$PWD/state}   # holds the generated 2-bit head screen (~250 MB) and the autotune results
IMAGE=${IMAGE:-nemochonk-spark:nvfp4}
NAME=${NAME:-nemochonk}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-nemochonk}
PORT=${PORT:-8000}
HOST=${HOST:-127.0.0.1}
SPARSE_EXPERTS=${SPARSE_EXPERTS:-1} # 1 = my sparse 4-bit expert kernel for decode steps of 1-16 tokens, 0 = FlashInfer's kernels
OVERLAP=${OVERLAP:-1}         # 1 = run the sparse experts beside the rest of the layer when decoding (needs SPARSE_EXPERTS=1), 0 = one after the other
KEEP_ROWS=${KEEP_ROWS:-14}     # layers (0-28) that keep prompt-ready expert weights in memory: faster prompts, ~0.8 GB less chat cache each
TRUNK=${TRUNK:-nvfp4}        # nvfp4 (fastest) | mixed (ten blocks stay FP8) | fp8 (closest to the original)
FP8_HEAD=${FP8_HEAD:-1}      # 1 = 8-bit output head (FP32 logits kept), 0 = BF16 head
Q2_HEAD=${Q2_HEAD:-1}        # 1 = 2-bit screen + exact FP8 rescore of the head when decoding (needs FP8_HEAD=1)
B12X=${B12X:-1}              # 1 = b12x MoE kernel for decode steps of 1-8 tokens
MTP=${MTP:-1}                # draft tokens per step; 1 is fastest on GB10, 0 = off
DRAFT_VOCAB=${DRAFT_VOCAB:-1} # 1 = drafter scores only the 32K most used tokens (output unchanged)
DRAFT_SAMPLING=${DRAFT_SAMPLING:-probabilistic} # probabilistic = sample the draft token, greedy = always its top token
AUTOTUNE=${AUTOTUNE:-1}      # 1 = time FlashInfer's kernel variants at first start and keep the fastest
GDP_FAST=${GDP_FAST:-1}      # 1 = fused GDP decode/prefill kernels, parser cache, MTP prefill row skip
TOPK=${TOPK:-adaptive}       # adaptive = 6-10 experts per token (90% of routing weight), full = always 10
CONTEXT=${CONTEXT:-1048576}
MEMORY=${MEMORY:-0.83}
PREFILL_CHUNK=${PREFILL_CHUNK:-8192} # prompt tokens per step
SEQS=${SEQS:-4}
q2_file="$STATE_DIR/q2-head-g64-v1.pt"
extra=(-e NEMO_B12X_DECODE="$B12X")
if [[ $SPARSE_EXPERTS == 1 ]]; then extra+=(-e NEMO_MOE4=1 -e NEMO_KEEP_ROWS="$KEEP_ROWS" -e NEMO_MEMORY_CAP="$(awk "BEGIN{print $MEMORY + 0.04}")" -e NEMO_OVERLAP="$OVERLAP" -e NEMO_OVERLAP_PRIORITY=experts); fi
case $TRUNK in   # the list says which trunk linears run in NVFP4; mounted so changing it needs no rebuild
  nvfp4) fp4_list=fp4-modules.json ;;
  mixed) fp4_list=fp4-modules-mixed.json; TRUNK=nvfp4 ;;
  fp8)   fp4_list= ;;
  *) echo "TRUNK must be nvfp4, mixed or fp8" >&2; exit 1 ;;
esac
if [[ -n $fp4_list ]]; then extra+=(-v "$PWD/tuning/$fp4_list:/tuning/fp4-modules.json:ro"); fi
if [[ $Q2_HEAD == 1 && $FP8_HEAD == 1 ]]; then
  if [[ ! -s $q2_file ]]; then
    echo "building the 2-bit head screen in $STATE_DIR (one time, ~1-2 minutes)"
    mkdir -p "$STATE_DIR"
    docker run --rm --gpus all --ipc host -v "$MODEL_DIR:/model:ro" -v "$STATE_DIR:/out" \
      -w /opt/sglang/lib/python3.12/site-packages/nemo_q2_head --entrypoint python "$IMAGE" \
      make_q2_head.py /model /out/q2-head-g64-v1.pt
  fi
  extra+=(-e NEMO_Q2_HEAD=1 -e NEMO_Q2_MARGIN=10 -v "$q2_file:/tuning/q2-head-g64-v1.pt:ro")
fi
if [[ $GDP_FAST == 1 ]]; then
  extra+=(-e VLLM_ML5_FAST_GDP_DECODE=1 -e VLLM_ML5_GDP_DECODE_FUSE_GATES=1 -e VLLM_ML5_GDP_PREFILL_PACK_QK=1
          -e VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT=1 -e VLLM_ML5_GDP_PREFILL_FUSE=1 -e VLLM_ML5_GDP_PREFILL_ZERO_COPY=1
          -e VLLM_ML5_GDP_PREFILL_CONV_PACK=1 -e VLLM_PARSER_DROP_INFO_CACHE=1 -e VLLM_ML5_MTP_SLICE_ROWS=1)
fi
if [[ $TOPK == adaptive ]]; then
  extra+=(-e VLLM_ML5_MOE_ADAPTIVE_TOPK=1 -e VLLM_ML5_MOE_TOPK_MIN=6 -e VLLM_ML5_MOE_TOPK_CUM_MASS=0.90
          -e VLLM_ML5_MOE_ADAPTIVE_EXCLUDE_LAYERS=0,1,27)
fi
tune=()
if [[ $AUTOTUNE == 1 ]]; then   # results are saved, so restarts reuse the same choices
  mkdir -p "$STATE_DIR/autotune"
  extra+=(-v "$STATE_DIR/autotune:/autotune-cache" -e VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/autotune-cache)
  tune=(--enable-flashinfer-autotune)
fi
case $DRAFT_SAMPLING in
  probabilistic|greedy) ;;
  *) echo "DRAFT_SAMPLING must be probabilistic or greedy" >&2; exit 1 ;;
esac
spec=()
if [[ $MTP != 0 ]]; then
  spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"draft_sample_method\":\"$DRAFT_SAMPLING\"}")
  if [[ $DRAFT_VOCAB == 1 ]]; then extra+=(-e NEMO_DRAFT_VOCAB=/tuning/draft-vocab-32768.json); fi
fi
docker run -d --name "$NAME" --restart unless-stopped --gpus all --ipc host --oom-score-adj 900 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e NEMO_TRUNK="$TRUNK" -e NEMO_FP8_HEAD="$FP8_HEAD" -e NEMO_CALIBRATE=0 "${extra[@]}" \
  -p "$HOST:$PORT:8000" -v "$MODEL_DIR:/model:ro" \
  "$IMAGE" serve /model --host 0.0.0.0 --port 8000 --served-model-name "$SERVED_MODEL_NAME" \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --moe-backend flashinfer_cutlass --dtype bfloat16 --max-num-seqs "$SEQS" --enable-prompt-tokens-details \
  --max-num-batched-tokens "$PREFILL_CHUNK" --max-model-len "$CONTEXT" --gpu-memory-utilization "$MEMORY" \
  --mm-encoder-attn-backend TORCH_SDPA "${tune[@]}" "${spec[@]}" "$@"
echo "started $NAME on $HOST:$PORT; first start takes ~5-10 minutes (load, JIT, CUDA graphs): docker logs -f $NAME"
