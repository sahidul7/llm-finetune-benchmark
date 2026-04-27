#!/bin/bash
# ─────────────────────────────────────────
#  Full pipeline: data → train → evaluate
#  Usage: bash scripts/run_all.sh
# ─────────────────────────────────────────

set -e
CONFIG="config/training_config.yaml"

echo "==> Step 1: Prepare dataset"
python -m src.data.prepare_dataset --config $CONFIG

echo "==> Step 2: Fine-tune model"
python -m src.training.train --config $CONFIG

echo "==> Step 3: Evaluate and benchmark"
python -m src.evaluation.evaluate --config $CONFIG

echo "==> Done. Check outputs/ for results."
