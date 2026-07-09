from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def _sine(sr: int, seconds: float, freq: float) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    return 0.2 * np.sin(2 * np.pi * freq * t).astype(np.float32)


def _noise_like(waveform: np.ndarray, scale: float = 0.02) -> np.ndarray:
    return waveform + scale * np.random.randn(*waveform.shape).astype(np.float32)


def build_split(root: Path, split: str, count: int, sample_rate: int) -> None:
    clean_dir = root / split / 'clean'
    noisy_dir = root / split / 'noisy'
    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(count):
        freq = 180 + idx * 25
        clean = _sine(sample_rate, seconds=0.5, freq=freq)
        noisy = _noise_like(clean)
        name = f'sample_{idx:03d}.wav'
        sf.write(clean_dir / name, clean, sample_rate)
        sf.write(noisy_dir / name, noisy, sample_rate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--sample-rate', type=int, default=16000)
    parser.add_argument('--train-count', type=int, default=8)
    parser.add_argument('--valid-count', type=int, default=2)
    args = parser.parse_args()

    np.random.seed(42)
    build_split(args.root, 'train', args.train_count, args.sample_rate)
    build_split(args.root, 'valid', args.valid_count, args.sample_rate)
    print(f'Sample dataset created at {args.root}')


if __name__ == '__main__':
    main()
