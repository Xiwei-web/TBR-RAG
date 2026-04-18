#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$PWD/src"

python -m tbr_rag.train.dpo \
  --paths configs/paths.yaml \
  --model configs/model.yaml \
  --dpo configs/dpo.yaml
