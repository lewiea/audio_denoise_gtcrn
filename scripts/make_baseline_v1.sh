#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/make_baseline_v1.sh [DATA_ROOT] [prepare_args...]

Bootstrap the baseline_v1 dataset workspace, generate paired train/valid audio,
and run dataset auditing.

Examples:
  bash scripts/make_baseline_v1.sh data
  bash scripts/make_baseline_v1.sh data --train-count 1000 --valid-count 200

Environment:
  PYTHON_BIN   Python interpreter used to run the project scripts (default: python)

Forwarded prepare args:
  --train-count N
  --valid-count N
  --sample-rate N
  --segment-seconds S
  --snr-min DB
  --snr-max DB
  --valid-snr-step DB
  --resample
  --seed N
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

OUTPUT_ROOT="$DATA_ROOT/prepared/baseline_v1"
AUDIT_JSON="$OUTPUT_ROOT/audit.json"

bash "$PROJECT_ROOT/scripts/download_sources.sh" "$DATA_ROOT"

"$PYTHON_BIN" "$PROJECT_ROOT/scripts/prepare_baseline_dataset.py" \
  --clean-root "$DATA_ROOT/raw/librispeech" \
  --noise-root "$DATA_ROOT/raw/musan" \
  --noise-root "$DATA_ROOT/raw/demand" \
  --output-root "$OUTPUT_ROOT" \
  "$@"

"$PYTHON_BIN" "$PROJECT_ROOT/scripts/dataset_audit.py" \
  --root "$OUTPUT_ROOT" \
  --output-json "$AUDIT_JSON"

echo "Baseline dataset ready at $OUTPUT_ROOT"
echo "Audit report: $AUDIT_JSON"
echo "Next step: python scripts/train.py --config configs/train_gtcrn.yaml"
