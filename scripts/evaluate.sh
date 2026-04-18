#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$PWD/src"

python -m tbr_rag.eval.evaluate \
  --paths configs/paths.yaml \
  --model configs/model.yaml \
  --eval configs/eval.yaml
