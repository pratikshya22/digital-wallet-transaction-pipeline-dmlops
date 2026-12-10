#!/usr/bin/env bash
# Build a portable zip for submission / transfer to another machine.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NAME="${1:-digital_wallet_mlops_pipeline}"
OUT="${2:-$(dirname "$ROOT")/${NAME}.zip}"

chmod +x start.sh scripts/*.sh 2>/dev/null || true
mkdir -p reports
touch reports/.gitkeep

echo "Creating $OUT ..."
rm -f "$OUT"

zip -r "$OUT" . \
  -x ".venv/*" \
  -x "*/.venv/*" \
  -x "*__pycache__/*" \
  -x "*.pyc" \
  -x "*.pyo" \
  -x ".git/*" \
  -x "*/.git/*" \
  -x ".cursor/*" \
  -x "reports/data_validation_report.json" \
  -x "reports/*_report.json" \
  -x "*.pdf" \
  -x ".DS_Store" \
  -x "*/.DS_Store"

echo "Done: $OUT ($(du -h "$OUT" | cut -f1))"
