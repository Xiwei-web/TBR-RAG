#!/usr/bin/env bash
set -euo pipefail

mkdir -p data/processed/train
mkdir -p data/processed/val
mkdir -p data/processed/test
mkdir -p outputs/thoughts outputs/preferences outputs/checkpoints
mkdir -p outputs/retrieval outputs/eval

echo "Created data and output directories."
echo "Please place normalized samples at:"
echo "  data/processed/train/samples.jsonl"
echo "  data/processed/val/samples.jsonl"
echo "  data/processed/test/samples.jsonl"
