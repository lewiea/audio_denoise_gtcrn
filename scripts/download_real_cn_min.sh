#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/download_real_cn_min.sh [DATA_ROOT]

Download the minimum real-data subset for Chinese denoising experiments:
- AISHELL-1 main corpus + supplementary resources
- A small diverse DEMAND 16k noise subset

This intentionally skips MUSAN/full DEMAND to reduce first-run download time.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${1:-data}"
AISHELL_ROOT="$DATA_ROOT/raw/aishell1"
DEMAND_ROOT="$DATA_ROOT/raw/demand"
mkdir -p "$AISHELL_ROOT" "$DEMAND_ROOT"

cd "$PROJECT_ROOT"

echo "[1/4] Downloading AISHELL-1 main corpus"
wget -c https://openslr.elda.org/resources/33/data_aishell.tgz -O "$AISHELL_ROOT/data_aishell.tgz"

echo "[2/4] Downloading AISHELL-1 supplementary resources"
wget -c https://openslr.elda.org/resources/33/resource_aishell.tgz -O "$AISHELL_ROOT/resource_aishell.tgz"

echo "[3/4] Extracting AISHELL-1"
tar -xzf "$AISHELL_ROOT/data_aishell.tgz" -C "$AISHELL_ROOT"
tar -xzf "$AISHELL_ROOT/resource_aishell.tgz" -C "$AISHELL_ROOT"

echo "[4/4] Downloading compact DEMAND 16k subset"
for name in OOFFICE_16k PCAFETER_16k PRESTO_16k TBUS_16k NFIELD_16k; do
  echo "Downloading $name"
  wget -c "https://zenodo.org/records/1227121/files/${name}.zip?download=1" -O "$DEMAND_ROOT/${name}.zip"
  unzip -oq "$DEMAND_ROOT/${name}.zip" -d "$DEMAND_ROOT"
done

echo "Minimal Chinese real-data subset ready under $DATA_ROOT/raw"
echo "AISHELL root: $AISHELL_ROOT"
echo "DEMAND root: $DEMAND_ROOT"
