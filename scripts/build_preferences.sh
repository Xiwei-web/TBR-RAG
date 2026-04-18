#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$PWD/src"

python -m tbr_rag.pipelines.build_preferences \
  --paths configs/paths.yaml \
  --retrieval configs/retrieval.yaml \
  --thought configs/thought.yaml \
  --model configs/model.yaml

python -m tbr_rag.pipelines.export_dpo_data \
  --paths configs/paths.yaml
