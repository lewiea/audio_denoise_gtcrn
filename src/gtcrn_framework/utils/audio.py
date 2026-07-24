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
    center: bool = True
    pad_mode: str = 'reflect'
    window_periodic: bool = True

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError('sample_rate must be positive')
        if not 0 < self.hop_length <= self.win_length <= self.n_fft:
            raise ValueError('Expected 0 < hop_length <= win_length <= n_fft')
        if self.pad_mode not in {'reflect', 'constant', 'replicate', 'circular'}:
            raise ValueError(f'Unsupported STFT pad_mode: {self.pad_mode}')
        if not self.center:
            raise ValueError('center=False is not supported by the zero-endpoint sqrt-Hann analysis/synthesis pair')

    @property
    def window(self) -> torch.Tensor:
        return torch.hann_window(self.win_length, periodic=self.window_periodic).sqrt()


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
    window = config.window.to(device=waveform.device, dtype=waveform.dtype)
    pad_mode = config.pad_mode
    if pad_mode == 'reflect' and waveform.shape[-1] <= config.n_fft // 2:
        pad_mode = 'constant'
    complex_spec = torch.stft(
        waveform,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=window,
        center=config.center,
        pad_mode=pad_mode,
        return_complex=True,
    )
    return torch.view_as_real(complex_spec)


def istft(spec: torch.Tensor, config: AudioConfig, length: int | None = None) -> torch.Tensor:
    window = config.window.to(device=spec.device, dtype=spec.dtype)
    complex_spec = torch.complex(spec[..., 0], spec[..., 1])
    return torch.istft(
        complex_spec,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=window,
        center=config.center,
        length=length,
    )
