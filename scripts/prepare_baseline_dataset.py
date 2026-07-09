from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gtcrn_framework.data_prep import PreparedExample, choose_segment, load_mono_audio, mix_clean_and_noise, save_audio, scan_audio_files, write_manifest_jsonl


def _prepare_split(
    split: str,
    count: int,
    clean_files: list[Path],
    noise_files: list[Path],
    output_root: Path,
    sample_rate: int,
    segment_seconds: float,
    snr_min: float,
    snr_max: float,
    rng: np.random.Generator,
) -> list[PreparedExample]:
    target_samples = int(sample_rate * segment_seconds)
    examples: list[PreparedExample] = []
    split_clean_dir = output_root / split / 'clean'
    split_noisy_dir = output_root / split / 'noisy'
    split_clean_dir.mkdir(parents=True, exist_ok=True)
    split_noisy_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(count):
        clean_path = clean_files[idx % len(clean_files)]
        noise_path = noise_files[idx % len(noise_files)]
        clean_wave = choose_segment(load_mono_audio(clean_path, sample_rate), target_samples, rng)
        noise_wave = choose_segment(load_mono_audio(noise_path, sample_rate), target_samples, rng)
        snr_db = float(rng.uniform(snr_min, snr_max)) if snr_max != snr_min else float(snr_min)
        noisy_wave = mix_clean_and_noise(clean_wave, noise_wave, snr_db)
        item_id = f'{split}_{idx:05d}'
        save_audio(split_clean_dir / f'{item_id}.wav', clean_wave, sample_rate)
        save_audio(split_noisy_dir / f'{item_id}.wav', noisy_wave, sample_rate)
        examples.append(
            PreparedExample(
                split=split,
                item_id=item_id,
                clean_source=str(clean_path),
                noise_source=str(noise_path),
                snr_db=snr_db,
                sample_rate=sample_rate,
                duration_seconds=segment_seconds,
            )
        )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--clean-root', type=Path, required=True)
    parser.add_argument('--noise-root', type=Path, action='append', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--sample-rate', type=int, default=16000)
    parser.add_argument('--train-count', type=int, default=1000)
    parser.add_argument('--valid-count', type=int, default=200)
    parser.add_argument('--segment-seconds', type=float, default=3.0)
    parser.add_argument('--snr-min', type=float, default=-5.0)
    parser.add_argument('--snr-max', type=float, default=20.0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    clean_files = scan_audio_files(args.clean_root)
    noise_files: list[Path] = []
    for noise_root in args.noise_root:
        noise_files.extend(scan_audio_files(noise_root))

    if not clean_files:
        raise ValueError(f'No clean wav files found under {args.clean_root}')
    if not noise_files:
        raise ValueError('No noise wav files found under provided noise roots')
    if args.train_count < 0 or args.valid_count < 0:
        raise ValueError('train-count and valid-count must be non-negative')
    if args.segment_seconds <= 0:
        raise ValueError('segment-seconds must be positive')

    rng = np.random.default_rng(args.seed)
    rng.shuffle(clean_files)
    rng.shuffle(noise_files)

    args.output_root.mkdir(parents=True, exist_ok=True)
    train_examples = _prepare_split(
        split='train',
        count=args.train_count,
        clean_files=clean_files,
        noise_files=noise_files,
        output_root=args.output_root,
        sample_rate=args.sample_rate,
        segment_seconds=args.segment_seconds,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
        rng=rng,
    )
    valid_examples = _prepare_split(
        split='valid',
        count=args.valid_count,
        clean_files=list(reversed(clean_files)),
        noise_files=list(reversed(noise_files)),
        output_root=args.output_root,
        sample_rate=args.sample_rate,
        segment_seconds=args.segment_seconds,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
        rng=rng,
    )
    manifest_path = args.output_root / 'manifest.jsonl'
    write_manifest_jsonl(manifest_path, [*train_examples, *valid_examples])
    summary = {
        'train_count': len(train_examples),
        'valid_count': len(valid_examples),
        'manifest': str(manifest_path),
        'output_root': str(args.output_root),
    }
    print(f'Prepared baseline dataset at {args.output_root}')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
