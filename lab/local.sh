#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]] && command -v nvidia-smi >/dev/null; then
  gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | sort -k2nr | head -1 | cut -d, -f1)
  if [[ -n "$gpu" ]]; then export CUDA_VISIBLE_DEVICES="$gpu"; fi
fi
if [[ "${1:-}" == "run.py" ]]; then
  for ((i=2; i<=$#; i++)); do
    if [[ "${!i}" == "--judge_id" ]]; then
      j=$((i+1))
      if [[ "${!j:-qwen25}" != "qwen25" ]]; then export PYTHONPATH="$PWD/../.venv/qwen3"; fi
    elif [[ "${!i}" == --judge_id=* && "${!i}" != --judge_id=qwen25 ]]; then
      export PYTHONPATH="$PWD/../.venv/qwen3"
    fi
  done
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
case "${1:-}" in
  run.py|study.py|demo.py|batch.py) module="experiments.${1%.py}" ;;
  verify_run.py|verify_transfer.py|audit_study.py|report.py) module="evaluation.${1%.py}" ;;
  official.py|ensemble.py|iau.py) module="attacks.${1%.py}" ;;
  *) module="" ;;
esac
if [[ -n "$module" ]]; then
  shift
  set -- -m "$module" "$@"
fi
exec "${PYTHON:-../.venv/bin/python}" "$@"
