#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/download_real_cn_remaining.sh [DATA_ROOT]

Continue downloading the remaining real datasets after the minimal Chinese subset:
- MUSAN full corpus
- Remaining DEMAND 16k subsets not included in the minimal stage
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${1:-data}"
MUSAN_ROOT="$DATA_ROOT/raw/musan"
DEMAND_ROOT="$DATA_ROOT/raw/demand"
mkdir -p "$MUSAN_ROOT" "$DEMAND_ROOT"

cd "$PROJECT_ROOT"

echo "[1/2] Downloading MUSAN full corpus"
wget -c https://openslr.elda.org/resources/17/musan.tar.gz -O "$MUSAN_ROOT/musan.tar.gz"

echo "[1b/2] Extracting MUSAN"
tar -xzf "$MUSAN_ROOT/musan.tar.gz" -C "$MUSAN_ROOT"

echo "[2/2] Downloading remaining DEMAND 16k subsets"
for name in DKITCHEN_16k DLIVING_16k DWASHING_16k NPARK_16k NRIVER_16k OHALLWAY_16k OMEETING_16k PSTATION_16k SPSQUARE_16k STRAFFIC_16k TCAR_16k TMETRO_16k; do
  echo "Downloading $name"
  wget -c "https://zenodo.org/records/1227121/files/${name}.zip?download=1" -O "$DEMAND_ROOT/${name}.zip"
  unzip -oq "$DEMAND_ROOT/${name}.zip" -d "$DEMAND_ROOT"
done

echo "Remaining real datasets ready under $DATA_ROOT/raw"
echo "MUSAN root: $MUSAN_ROOT"
echo "DEMAND root: $DEMAND_ROOT"
