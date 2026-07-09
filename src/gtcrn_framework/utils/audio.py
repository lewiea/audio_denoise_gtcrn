from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import torch


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 256
    win_length: int = 512

    @property
    def window(self) -> torch.Tensor:
        return torch.hann_window(self.win_length).pow(0.5)


def load_audio(path: str | Path, sample_rate: int) -> torch.Tensor:
    waveform, sr = sf.read(str(path), dtype="float32")
    if sr != sample_rate:
        raise ValueError(f"Expected sample rate {sample_rate}, got {sr} for {path}")
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    return torch.from_numpy(waveform)


def save_audio(path: str | Path, waveform: torch.Tensor, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), waveform.detach().cpu().numpy(), sample_rate)


def stft(waveform: torch.Tensor, config: AudioConfig) -> torch.Tensor:
    window = config.window.to(waveform.device)
    return torch.stft(
        waveform,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=window,
        return_complex=False,
    )


def istft(spec: torch.Tensor, config: AudioConfig, length: int | None = None) -> torch.Tensor:
    window = config.window.to(spec.device)
    complex_spec = torch.complex(spec[..., 0], spec[..., 1])
    return torch.istft(
        complex_spec,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=window,
        length=length,
    )
