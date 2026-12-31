#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cat >"$tmp/docker" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$@" >"$DOCKER_ARGS_FILE"
EOF
chmod +x "$tmp/docker"

run_case() {
  local label=$1 expected_served=$2 expected_container=$3
  shift 3

  (
    cd "$repo_dir"
    env -u NAME -u SERVED_MODEL_NAME -u HOST \
      PATH="$tmp:$PATH" \
      DOCKER_ARGS_FILE="$tmp/$label.args" \
      STATE_DIR="$tmp/state-$label" \
      MODEL_DIR="$tmp/model" \
      IMAGE=test-image \
      PORT=8000 \
      SPARSE_EXPERTS=0 \
      Q2_HEAD=0 \
      GDP_FAST=0 \
      TOPK=full \
      TRUNK=fp8 \
      "$@" bash ./start.sh >"$tmp/$label.out"
  )

  local arg='' previous='' actual_served='' actual_container=''
  while IFS= read -r arg; do
    case $previous in
      --served-model-name) actual_served=$arg ;;
      --name) actual_container=$arg ;;
    esac
    previous=$arg
  done <"$tmp/$label.args"

  if [[ $actual_served != "$expected_served" ]]; then
    printf '%s: expected served model %q, got %q\n' "$label" "$expected_served" "$actual_served" >&2
    return 1
  fi
  if [[ $actual_container != "$expected_container" ]]; then
    printf '%s: expected container %q, got %q\n' "$label" "$expected_container" "$actual_container" >&2
    return 1
  fi
}

run_case default nemochonk nemochonk
run_case custom-model custom-model nemochonk SERVED_MODEL_NAME=custom-model
run_case container-only nemochonk container-only NAME=container-only
run_case host-override nemochonk nemochonk HOST=0.0.0.0

if ! grep -Fx '0.0.0.0:8000:8000' "$tmp/host-override.args" >/dev/null; then
  printf 'host-override: Docker port mapping does not use HOST\n' >&2
  exit 1
fi
if ! grep -F 'started nemochonk on 0.0.0.0:8000;' "$tmp/host-override.out" >/dev/null; then
  printf 'host-override: status message does not use HOST\n' >&2
  exit 1
fi
if ! grep -Fx '127.0.0.1:8000:8000' "$tmp/default.args" >/dev/null; then
  printf 'default: Docker port mapping is not local-only\n' >&2
  exit 1
fi

printf 'start.sh tests passed\n'
