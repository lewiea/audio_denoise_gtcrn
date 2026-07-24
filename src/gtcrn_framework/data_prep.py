from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly
from math import gcd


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


def validate_minimum_sample_rate(
    paths: Iterable[str | Path],
    minimum_sample_rate: int,
) -> None:
    if minimum_sample_rate <= 0:
        raise ValueError('minimum_sample_rate must be positive')
    undersampled: list[tuple[Path, int]] = []
    for value in paths:
        path = Path(value)
        rate = int(sf.info(str(path)).samplerate)
        if rate < minimum_sample_rate:
            undersampled.append((path, rate))
    if undersampled:
        preview = ', '.join(f'{path}:{rate}' for path, rate in undersampled[:5])
        raise ValueError(
            f'Source audio below minimum_sample_rate={minimum_sample_rate}: {preview}'
        )


def load_mono_audio(path: str | Path, sample_rate: int, *, resample: bool = False) -> np.ndarray:
    waveform, sr = sf.read(str(path), dtype='float32')
    if sr != sample_rate:
        if not resample:
            raise ValueError(f'Expected sample rate {sample_rate}, got {sr} for {path}')
        divisor = gcd(int(sr), int(sample_rate))
        waveform = resample_poly(waveform, sample_rate // divisor, int(sr) // divisor, axis=0)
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
    waveform = np.asarray(waveform)
    if waveform.size == 0:
        raise ValueError('Cannot compute RMS of an empty waveform')
    return float(np.sqrt(np.mean(np.square(waveform), dtype=np.float64)))


def active_rms(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    relative_threshold_db: float = -40.0,
) -> float:
    """Approximate active-speech RMS using an energy gate relative to the loudest frame."""

    frame_length = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    hop_length = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    if waveform.size < frame_length:
        return rms(waveform)
    starts = np.arange(0, waveform.size - frame_length + 1, hop_length)
    squared = np.square(waveform, dtype=np.float64)
    cumulative = np.pad(np.cumsum(squared), (1, 0))
    frame_power = (cumulative[starts + frame_length] - cumulative[starts]) / frame_length
    peak_power = float(frame_power.max(initial=0.0))
    if peak_power <= 1e-12:
        return 0.0
    threshold = peak_power * 10 ** (relative_threshold_db / 10.0)
    active = frame_power[frame_power >= threshold]
    return float(np.sqrt(active.mean() + 1e-12))


def prepare_room_impulse_response(
    rir: np.ndarray,
    sample_rate: int,
    *,
    max_seconds: float = 1.0,
    direct_path_threshold_db: float = -20.0,
) -> np.ndarray:
    """Trim, direct-align and energy-normalize a mono room impulse response.

    The first sample within ``direct_path_threshold_db`` of the global peak is
    treated as the direct arrival. Removing the propagation delay is essential:
    the dry target must not ask a causal enhancer to predict future speech.
    """

    rir = np.asarray(rir, dtype=np.float32).reshape(-1)
    if rir.size == 0 or not np.isfinite(rir).all():
        raise ValueError('RIR must be non-empty and finite')
    if max_seconds <= 0:
        raise ValueError('max_seconds must be positive')
    if direct_path_threshold_db >= 0:
        raise ValueError('direct_path_threshold_db must be negative')
    peak = float(np.max(np.abs(rir), initial=0.0))
    if peak <= 1e-8:
        raise ValueError('RIR is silent')
    threshold = peak * 10 ** (direct_path_threshold_db / 20.0)
    candidates = np.flatnonzero(np.abs(rir) >= threshold)
    if candidates.size == 0:  # pragma: no cover - peak itself always qualifies
        raise ValueError('Unable to detect the RIR direct path')
    direct_index = int(candidates[0])
    max_samples = max(1, int(round(max_seconds * sample_rate)))
    aligned = rir[direct_index : direct_index + max_samples]
    energy = float(np.sqrt(np.sum(np.square(aligned), dtype=np.float64)))
    if energy <= 1e-8:
        raise ValueError('Aligned RIR has no energy')
    return (aligned / energy).astype(np.float32)


def convolve_aligned_rir(
    dry_with_history: np.ndarray,
    rir: np.ndarray,
    target_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned dry target and reverberant speech with a full RIR tail.

    ``dry_with_history`` must contain ``len(rir)-1`` samples of pre-roll before
    the target. Cropping after that history avoids the artificial zero-tail at
    every randomly sampled training segment boundary.
    """

    dry = np.asarray(dry_with_history, dtype=np.float32).reshape(-1)
    rir = np.asarray(rir, dtype=np.float32).reshape(-1)
    if target_samples <= 0:
        raise ValueError('target_samples must be positive')
    history = rir.size - 1
    required = target_samples + history
    if rir.size == 0 or dry.size < required:
        raise ValueError(
            f'Need at least {required} dry samples for RIR convolution, got {dry.size}'
        )
    reverberant = fftconvolve(dry, rir, mode='full')
    clean_target = dry[history : history + target_samples]
    speech_input = reverberant[history : history + target_samples]
    return clean_target.astype(np.float32), speech_input.astype(np.float32)


def mix_speech_target_and_noise(
    speech_input: np.ndarray,
    clean_target: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    *,
    sample_rate: int,
    peak_limit: float = 0.999,
    minimum_noise_rms: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mix additive noise around a possibly reverberant speech input.

    SNR is measured from ``speech_input`` (not the dry target). The same final
    anti-clipping gain is applied to target, speech, noise and mixture so their
    algebraic relationship and phase supervision remain exact.
    """

    if not (speech_input.shape == clean_target.shape == noise.shape):
        raise ValueError('speech_input, clean_target and noise shapes must match')
    if minimum_noise_rms <= 0:
        raise ValueError('minimum_noise_rms must be positive')
    speech_rms = active_rms(speech_input, sample_rate)
    noise_rms = rms(noise)
    if noise_rms < minimum_noise_rms:
        raise ValueError(
            f'Noise RMS {noise_rms:.3e} is below minimum_noise_rms={minimum_noise_rms:.3e}'
        )
    target_noise_rms = speech_rms / (10 ** (snr_db / 20.0))
    noise_scale = target_noise_rms / noise_rms
    additive_noise = noise * noise_scale
    mixture = speech_input + additive_noise
    peak = max(
        float(np.max(np.abs(mixture), initial=0.0)),
        float(np.max(np.abs(clean_target), initial=0.0)),
        float(np.max(np.abs(speech_input), initial=0.0)),
        float(np.max(np.abs(additive_noise), initial=0.0)),
    )
    common_gain = min(1.0, peak_limit / max(peak, 1e-12))
    return tuple(
        (value * common_gain).astype(np.float32)
        for value in (clean_target, mixture, additive_noise, speech_input)
    )


def mix_clean_and_noise_pair(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    *,
    sample_rate: int,
    peak_limit: float = 0.999,
) -> tuple[np.ndarray, np.ndarray]:
    """Mix at active-speech SNR and apply the same anti-clipping gain to target/input."""

    if clean.shape != noise.shape:
        raise ValueError(f'clean/noise shapes differ: {clean.shape} vs {noise.shape}')
    scaled_clean, mixed, _, _ = mix_speech_target_and_noise(
        clean,
        clean,
        noise,
        snr_db,
        sample_rate=sample_rate,
        peak_limit=peak_limit,
    )
    return scaled_clean, mixed


def mix_clean_and_noise(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    *,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Backward-compatible mixture-only wrapper.

    New paired-data code should use :func:`mix_clean_and_noise_pair` so the clean
    target receives the same anti-clipping gain as the mixture.
    """

    _, mixed = mix_clean_and_noise_pair(clean, noise, snr_db, sample_rate=sample_rate)
    return mixed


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
