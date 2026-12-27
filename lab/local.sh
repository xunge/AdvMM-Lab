#!/bin/bash
set -eu
cd "$(dirname "$0")"
base="$HOME/projects/codex1219/MultiGuard-Video/production"
export CLIP_PATH="${CLIP_PATH:-$base/work/clip}" QWEN_PATH="${QWEN_PATH:-$base/work/qwen}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec "${PYTHON:-$base/.venv/bin/python}" "$@"
