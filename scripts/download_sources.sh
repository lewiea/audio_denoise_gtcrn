#!/usr/bin/env bash
set -euo pipefail

TARGET_ROOT="${1:-data}"

mkdir -p \
  "$TARGET_ROOT/raw/librispeech" \
  "$TARGET_ROOT/raw/musan" \
  "$TARGET_ROOT/raw/demand" \
  "$TARGET_ROOT/raw/dns" \
  "$TARGET_ROOT/raw/vctk" \
  "$TARGET_ROOT/raw/aishell1" \
  "$TARGET_ROOT/manifests" \
  "$TARGET_ROOT/prepared/baseline_v1"

cat > "$TARGET_ROOT/SOURCES.md" <<'EOF'
# Dataset Sources

This workspace was bootstrapped for Audio Denoise GTCRN.

## First-priority downloads

1. LibriSpeech
- Official: https://www.openslr.org/12
- Recommended subsets: train-clean-100, dev-clean, optional test-clean
- Place extracted files under: raw/librispeech/

2. MUSAN
- Reference: https://arxiv.org/abs/1510.08484
- Recommended folders: noise/, music/, optional speech/
- Place extracted files under: raw/musan/

3. DEMAND
- Reference: https://inria.hal.science/hal-00796707/en
- Place extracted files under: raw/demand/

## Second-priority download

4. DNS Challenge
- Official: https://github.com/microsoft/dns-challenge
- Use primarily noise-related training resources
- Place extracted files under: raw/dns/

## Optional clean-speech extensions

5. VCTK
- Official: https://datashare.ed.ac.uk/handle/10283/2950
- Place extracted files under: raw/vctk/

6. AISHELL-1
- Official: https://www.openslr.org/33
- Place extracted files under: raw/aishell1/
EOF

echo "Bootstrapped dataset source layout at $TARGET_ROOT"
echo "Reference file: $TARGET_ROOT/SOURCES.md"
