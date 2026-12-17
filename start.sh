#!/usr/bin/env bash
# Serves Mistral 5 Nano from my NVFP4-expert checkpoint on one DGX Spark.
# Defaults = my production setup: mixed NVFP4/FP8 trunk, FP8 output head, MTP depth 1, 1M context, 4 users.
set -euo pipefail
cd "$(dirname "$0")"
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4}
IMAGE=${IMAGE:-nemochonk-spark:nvfp4}
NAME=${NAME:-nemochonk}
PORT=${PORT:-8000}
TRUNK=${TRUNK:-nvfp4}        # nvfp4 (fastest) | fp8 (closer to the original)
FP8_HEAD=${FP8_HEAD:-1}      # 1 = 8-bit output head (FP32 logits kept), 0 = BF16 head
MTP=${MTP:-1}                # draft tokens per step; 1 is fastest on GB10, 0 = off
CONTEXT=${CONTEXT:-1048576}
MEMORY=${MEMORY:-0.80}
SEQS=${SEQS:-4}
spec=()
if [[ $MTP != 0 ]]; then spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}"); fi
docker run -d --name "$NAME" --restart unless-stopped --gpus all --ipc host \
  -e NEMO_TRUNK="$TRUNK" -e NEMO_FP8_HEAD="$FP8_HEAD" -e NEMO_CALIBRATE=0 \
  -p "127.0.0.1:$PORT:8000" -v "$MODEL_DIR:/model:ro" \
  "$IMAGE" serve /model --host 0.0.0.0 --port 8000 --served-model-name nemochonk \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --moe-backend flashinfer_cutlass --dtype bfloat16 --max-num-seqs "$SEQS" \
  --max-model-len "$CONTEXT" --gpu-memory-utilization "$MEMORY" \
  --mm-encoder-attn-backend TORCH_SDPA "${spec[@]}" "$@"
echo "started $NAME on 127.0.0.1:$PORT; first start takes ~3-5 minutes (load, JIT, CUDA graphs): docker logs -f $NAME"
