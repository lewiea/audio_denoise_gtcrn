from __future__ import annotations

import torch
import torch.nn as nn
from collections.abc import Mapping
from typing import Any

from gtcrn_framework.utils.audio import AudioConfig, istft


class HybridLoss(nn.Module):
    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 256,
        win_length: int = 512,
        audio_config: AudioConfig | Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if audio_config is None:
            self.audio_config = AudioConfig(n_fft=n_fft, hop_length=hop_length, win_length=win_length)
        elif isinstance(audio_config, Mapping):
            self.audio_config = AudioConfig(**audio_config)
        else:
            self.audio_config = audio_config
        self.mse = nn.MSELoss()

    def forward(self, pred_stft: torch.Tensor, true_stft: torch.Tensor) -> torch.Tensor:
        pred_real, pred_imag = pred_stft[..., 0], pred_stft[..., 1]
        true_real, true_imag = true_stft[..., 0], true_stft[..., 1]

        pred_mag = torch.sqrt(pred_real.square() + pred_imag.square() + 1e-12)
        true_mag = torch.sqrt(true_real.square() + true_imag.square() + 1e-12)

        pred_real_c = pred_real / pred_mag.pow(0.7)
        pred_imag_c = pred_imag / pred_mag.pow(0.7)
        true_real_c = true_real / true_mag.pow(0.7)
        true_imag_c = true_imag / true_mag.pow(0.7)

        real_loss = self.mse(pred_real_c, true_real_c)
        imag_loss = self.mse(pred_imag_c, true_imag_c)
        mag_loss = self.mse(pred_mag.pow(0.3), true_mag.pow(0.3))

        y_pred = istft(pred_stft, self.audio_config)
        y_true = istft(true_stft, self.audio_config)

        projection = (
            torch.sum(y_true * y_pred, dim=-1, keepdim=True) * y_true
            / (torch.sum(y_true.square(), dim=-1, keepdim=True) + 1e-8)
        )
        sisnr = -torch.log10(
            torch.norm(projection, dim=-1, keepdim=True).square()
            / (torch.norm(y_pred - projection, dim=-1, keepdim=True).square() + 1e-8)
            + 1e-8
        ).mean()

        return 30 * (real_loss + imag_loss) + 70 * mag_loss + sisnr
