from __future__ import annotations

import torch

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
