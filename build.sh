#!/usr/bin/env bash
# Builds the serving image from public sources. About 20-30 minutes on a DGX Spark (most of it the FlashInfer MoE build).
set -euo pipefail
cd "$(dirname "$0")"
FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
TAG=${TAG:-nemochonk-spark:nvfp4}
if [[ ! -d engine ]]; then
  git clone https://github.com/mistral/Mistral5-NemoChonk-Preview engine
fi
git -C engine checkout -q --detach "$FORK_COMMIT"
git -C engine reset -q --hard "$FORK_COMMIT"
git -C engine clean -qfd
git -C engine apply ../patches/nemochonk-sm121.diff
git -C engine apply ../patches/gdp-adaptive-experts.diff
git -C engine apply ../patches/sparse-experts.diff
git -C engine apply ../patches/expert-overlap.diff
git -C engine apply ../patches/prompt-reading.diff
git -C engine apply ../patches/drafter-shortcut.diff
git -C engine apply ../patches/decode-router.diff
docker build ${BASE_IMAGE:+--build-arg BASE_IMAGE=$BASE_IMAGE} -t "$TAG" -f docker/Dockerfile .
echo "built $TAG"
