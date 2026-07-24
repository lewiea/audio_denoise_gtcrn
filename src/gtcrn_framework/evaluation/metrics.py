from __future__ import annotations

from math import gcd

import numpy as np
import torch
from scipy.signal import resample_poly

from gtcrn_framework.utils import AudioConfig, stft


def si_snr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    projection = (torch.sum(pred * target, dim=-1, keepdim=True) / (torch.sum(target.square(), dim=-1, keepdim=True) + 1e-8)) * target
    noise = pred - projection
    ratio = (torch.sum(projection.square(), dim=-1) + 1e-8) / (torch.sum(noise.square(), dim=-1) + 1e-8)
    return 10 * torch.log10(ratio + 1e-8).mean()


def compute_basic_metrics(pred_waveform: torch.Tensor, target_waveform: torch.Tensor, audio_config: AudioConfig | None = None) -> dict[str, float | None]:
    if audio_config is None:
        audio_config = AudioConfig()

    pred_stft = stft(pred_waveform, audio_config)
    target_stft = stft(target_waveform, audio_config)
    stft_l1 = torch.mean(torch.abs(pred_stft - target_stft)).item()

    return {
        'si_snr': float(si_snr(pred_waveform, target_waveform).item()),
        'stft_l1': float(stft_l1),
        'stoi': None,
        'pesq': None,
    }


def wideband_pesq(
    pred_waveform: torch.Tensor | np.ndarray,
    target_waveform: torch.Tensor | np.ndarray,
    sample_rate: int,
) -> float:
    """Compute ITU-T P.862.2 wideband PESQ after a shared 16 kHz resample.

    The commonly used PESQ implementation accepts only 8 or 16 kHz. A shared
    peak gain is allowed solely to keep inputs in range; independent
    normalization would hide enhancement gain errors and is intentionally not
    performed.
    """

    try:
        from pesq import pesq as pesq_fn
    except ImportError as exc:  # pragma: no cover - exercised when optional dependency is absent
        raise RuntimeError("PESQ evaluation requires: pip install -e '.[metrics]'") from exc

    pred = pred_waveform.detach().cpu().numpy() if torch.is_tensor(pred_waveform) else np.asarray(pred_waveform)
    target = target_waveform.detach().cpu().numpy() if torch.is_tensor(target_waveform) else np.asarray(target_waveform)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    common_length = min(pred.size, target.size)
    pred = pred[:common_length]
    target = target[:common_length]
    if sample_rate != 16000:
        divisor = gcd(int(sample_rate), 16000)
        up, down = 16000 // divisor, int(sample_rate) // divisor
        pred = resample_poly(pred, up, down)
        target = resample_poly(target, up, down)
    common_peak = max(float(np.max(np.abs(pred), initial=0.0)), float(np.max(np.abs(target), initial=0.0)), 1e-8)
    common_gain = min(1.0, 0.99 / common_peak)
    return float(pesq_fn(16000, target * common_gain, pred * common_gain, 'wb'))


def log_spectral_distance(
    pred_waveform: torch.Tensor,
    target_waveform: torch.Tensor,
    audio_config: AudioConfig,
    min_hz: float = 0.0,
    max_hz: float | None = None,
) -> float:
    pred_spec = stft(pred_waveform, audio_config)
    target_spec = stft(target_waveform, audio_config)
    pred_power = pred_spec.square().sum(dim=-1).clamp_min(1e-10)
    target_power = target_spec.square().sum(dim=-1).clamp_min(1e-10)
    frequencies = torch.linspace(
        0.0,
        audio_config.sample_rate / 2,
        pred_power.shape[-2],
        device=pred_power.device,
    )
    upper = audio_config.sample_rate / 2 if max_hz is None else min(max_hz, audio_config.sample_rate / 2)
    band = (frequencies >= min_hz) & (frequencies < upper)
    if not bool(band.any()):
        return float('nan')
    difference_db = 10.0 * torch.log10(
        pred_power[..., band, :] / target_power[..., band, :]
    )
    return float(torch.sqrt(difference_db.square().mean()).item())


def target_active_band_nmse(
    pred_waveform: torch.Tensor,
    target_waveform: torch.Tensor,
    audio_config: AudioConfig,
    min_hz: float,
    max_hz: float,
    *,
    activity_floor_db: float = -35.0,
    minimum_band_energy_ratio_db: float = -50.0,
) -> float:
    """Complex NMSE across a band during target-active frames, in dB.

    Activity is target-derived per frame, but the numerator covers *every* bin
    in each active frame. Therefore inter-harmonic residual noise is visible.
    A score below 0 dB means the complex reconstruction error carries less
    energy than the target itself; deleting the entire band scores exactly 0 dB.
    """

    pred_spec = stft(pred_waveform, audio_config)
    target_spec = stft(target_waveform, audio_config)
    frequencies = torch.linspace(
        0.0,
        audio_config.sample_rate / 2,
        pred_spec.shape[-3],
        device=pred_spec.device,
    )
    band = (frequencies >= min_hz) & (frequencies < min(max_hz, audio_config.sample_rate / 2))
    if not bool(band.any()):
        return float('nan')
    pred_band = pred_spec[..., band, :, :]
    target_band = target_spec[..., band, :, :]
    target_power = target_band.square().sum(dim=-1)
    full_target_energy = target_spec.square().sum()
    band_energy = target_power.sum()
    minimum_ratio = 10 ** (minimum_band_energy_ratio_db / 10.0)
    if full_target_energy <= 1e-10 or band_energy < full_target_energy * minimum_ratio:
        return float('nan')
    frame_power = target_power.sum(dim=-2, keepdim=True)
    utterance_peak = frame_power.amax(dim=-1, keepdim=True)
    relative_floor = 10 ** (activity_floor_db / 10.0)
    active_frames = (frame_power >= utterance_peak * relative_floor) & (utterance_peak > 1e-10)
    active_float = active_frames.to(target_power.dtype)
    target_energy = (target_power * active_float).sum()
    if target_energy <= 1e-10:
        return float('nan')
    error_energy = ((pred_band - target_band).square().sum(dim=-1) * active_float).sum()
    return float((10.0 * torch.log10((error_energy + 1e-10) / (target_energy + 1e-10))).item())
