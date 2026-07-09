#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/make_sample_dataset_cn.sh [DATA_ROOT] [sample_args...]

Generate a tiny Chinese-oriented sample dataset under DATA_ROOT/sample_cn,
then validate the paired noisy/clean layout with dataset_audit.py.

Examples:
  bash scripts/make_sample_dataset_cn.sh data
  bash scripts/make_sample_dataset_cn.sh data --train-count 8 --valid-count 2

Environment:
  PYTHON_BIN   Python interpreter used to run the project scripts (default: python)

Forwarded sample args:
  --sample-rate N
  --train-count N
  --valid-count N
EOF
}

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

DATA_ROOT="${1:-data}"
if [[ $# -gt 0 ]]; then
  shift
fi

SAMPLE_ROOT="$DATA_ROOT/sample_cn"
AUDIT_JSON="$SAMPLE_ROOT/audit.json"

"$PYTHON_BIN" "$PROJECT_ROOT/scripts/make_sample_dataset.py" \
  --root "$SAMPLE_ROOT" \
  "$@"

"$PYTHON_BIN" "$PROJECT_ROOT/scripts/dataset_audit.py" \
  --root "$SAMPLE_ROOT" \
  --output-json "$AUDIT_JSON" \
  --min-duration 0.05 \
  --max-duration 30.0

echo "Chinese sample dataset ready at $SAMPLE_ROOT"
echo "Audit report: $AUDIT_JSON"
echo "Next step: python scripts/train.py --config configs/train_gtcrn_cn_sample.yaml"
echo "Real-data baseline config: python scripts/train.py --config configs/train_gtcrn_cn.yaml"
