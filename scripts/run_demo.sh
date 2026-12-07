#!/usr/bin/env bash
# One-command local bootstrap: full pipeline at demo volume, serving tests, customer walkthrough, app.
#   bash scripts/run_demo.sh            # demo volume (~3-4 min)
#   CONFIG=smoke_test bash scripts/run_demo.sh   # ~20 s
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${CONFIG:-demo}"
export PYTHONPATH="$PWD/src:$PWD" MLFLOW_DISABLE_AGENT_HINT=1
python -m rcsi.pipeline --config "$CONFIG" --job all
python scripts/test_serving.py --config "$CONFIG"
python scripts/customer_walkthrough.py --config "$CONFIG"
echo "Starting the app: http://localhost:8501"
RCSI_CONFIG="$CONFIG" streamlit run app/app.py
