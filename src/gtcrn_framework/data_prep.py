from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf


@dataclass
class PreparedExample:
    split: str
    item_id: str
    clean_source: str
    noise_source: str
    snr_db: float
    sample_rate: int
    duration_seconds: float


def scan_audio_files(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(path for path in root.rglob('*.wav') if path.is_file())


def load_mono_audio(path: str | Path, sample_rate: int) -> np.ndarray:
    waveform, sr = sf.read(str(path), dtype='float32')
    if sr != sample_rate:
        raise ValueError(f'Expected sample rate {sample_rate}, got {sr} for {path}')
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    return waveform.astype(np.float32)


def ensure_min_length(waveform: np.ndarray, target_samples: int) -> np.ndarray:
    if waveform.shape[0] >= target_samples:
        return waveform
    repeats = int(np.ceil(target_samples / max(waveform.shape[0], 1)))
    tiled = np.tile(waveform, repeats)
    return tiled[:target_samples]


def choose_segment(waveform: np.ndarray, target_samples: int, rng: np.random.Generator) -> np.ndarray:
    if waveform.shape[0] == 0:
        raise ValueError('Waveform is empty')
    waveform = ensure_min_length(waveform, target_samples)
    if waveform.shape[0] == target_samples:
        return waveform.copy()
    start = int(rng.integers(0, waveform.shape[0] - target_samples + 1))
    return waveform[start : start + target_samples].copy()


def rms(waveform: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(waveform), dtype=np.float64) + 1e-12))


def mix_clean_and_noise(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    clean_rms = rms(clean)
    noise_rms = rms(noise)
    target_noise_rms = clean_rms / (10 ** (snr_db / 20.0))
    scale = 0.0 if noise_rms <= 1e-12 else target_noise_rms / noise_rms
    mixed = clean + noise * scale
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.999:
        mixed = mixed / peak * 0.999
    return mixed.astype(np.float32)


def save_audio(path: str | Path, waveform: np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), waveform, sample_rate)


def write_manifest_jsonl(path: str | Path, examples: Iterable[PreparedExample]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for example in examples:
            f.write(json.dumps(asdict(example), ensure_ascii=False) + '\n')


@dataclass
class SplitAudit:
    paired_count: int
    clean_only: list[str]
    noisy_only: list[str]
    too_short: list[str]
    too_long: list[str]
    sample_rates: list[int]
    clean_count: int
    noisy_count: int


def audit_split(root: str | Path, split: str, min_duration: float, max_duration: float) -> SplitAudit:
    root = Path(root)
    clean_dir = root / split / 'clean'
    noisy_dir = root / split / 'noisy'
    clean_files = {path.stem: path for path in sorted(clean_dir.glob('*.wav'))}
    noisy_files = {path.stem: path for path in sorted(noisy_dir.glob('*.wav'))}
    clean_only = sorted(set(clean_files) - set(noisy_files))
    noisy_only = sorted(set(noisy_files) - set(clean_files))
    paired_ids = sorted(set(clean_files) & set(noisy_files))

    too_short: list[str] = []
    too_long: list[str] = []
    sample_rates: set[int] = set()
    for item_id in paired_ids:
        clean_wave, clean_sr = sf.read(str(clean_files[item_id]), dtype='float32')
        noisy_wave, noisy_sr = sf.read(str(noisy_files[item_id]), dtype='float32')
        sample_rates.update([int(clean_sr), int(noisy_sr)])
        clean_duration = float(clean_wave.shape[0] / clean_sr)
        noisy_duration = float(noisy_wave.shape[0] / noisy_sr)
        duration = min(clean_duration, noisy_duration)
        if duration < min_duration:
            too_short.append(item_id)
        if duration > max_duration:
            too_long.append(item_id)

    return SplitAudit(
        paired_count=len(paired_ids),
        clean_only=clean_only,
        noisy_only=noisy_only,
        too_short=too_short,
        too_long=too_long,
        sample_rates=sorted(sample_rates),
        clean_count=len(clean_files),
        noisy_count=len(noisy_files),
    )
