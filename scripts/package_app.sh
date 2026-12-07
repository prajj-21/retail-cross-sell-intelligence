#!/usr/bin/env bash
# Vendors the pipeline package and configs into app/_vendor so the Databricks App container
# (which only receives the app/ folder) can import rcsi.*. Run before `databricks bundle deploy`.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
rm -rf "$ROOT/app/_vendor"
mkdir -p "$ROOT/app/_vendor"
cp -r "$ROOT/src/rcsi" "$ROOT/app/_vendor/rcsi"
cp -r "$ROOT/configs" "$ROOT/app/_vendor/configs"
find "$ROOT/app/_vendor" -name "__pycache__" -type d -prune -exec rm -rf {} +
echo "Vendored rcsi + configs into app/_vendor"
