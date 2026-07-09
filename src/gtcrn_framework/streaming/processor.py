from __future__ import annotations

import torch

from gtcrn_framework.utils import AudioConfig, istft, stft


class GTCRNStreamer:
    def __init__(self, model: torch.nn.Module, audio_config: AudioConfig, device: torch.device, emit_reserve: int | None = None):
        self.model = model.to(device).eval()
        self.audio_config = audio_config
        self.device = device
        self.emit_reserve = emit_reserve if emit_reserve is not None else audio_config.win_length
        self._buffer = torch.empty(0, dtype=torch.float32, device=device)
        self._emitted_samples = 0

    @torch.no_grad()
    def _run_model(self) -> torch.Tensor:
        spec = stft(self._buffer, self.audio_config)
        enhanced_spec = self.model(spec.unsqueeze(0))[0]
        return istft(enhanced_spec, self.audio_config, length=self._buffer.shape[0])

    @torch.no_grad()
    def process_chunk(self, chunk: torch.Tensor) -> torch.Tensor:
        chunk = chunk.to(self.device)
        if chunk.ndim != 1:
            raise ValueError('Streaming chunk must be a 1-D waveform tensor')
        self._buffer = torch.cat([self._buffer, chunk], dim=0)

        min_needed = self.audio_config.win_length + self.audio_config.hop_length
        if self._buffer.numel() < min_needed:
            return torch.empty(0, dtype=torch.float32, device=self.device)

        enhanced = self._run_model()
        max_emittable = max(self._buffer.shape[0] - self.emit_reserve, 0)
        if max_emittable <= self._emitted_samples:
            return torch.empty(0, dtype=torch.float32, device=self.device)

        piece = enhanced[self._emitted_samples:max_emittable].clone()
        self._emitted_samples = max_emittable
        return piece

    @torch.no_grad()
    def flush(self) -> torch.Tensor:
        if self._buffer.numel() == 0:
            return torch.empty(0, dtype=torch.float32, device=self.device)
        enhanced = self._run_model()
        piece = enhanced[self._emitted_samples:].clone()
        self._buffer = torch.empty(0, dtype=torch.float32, device=self.device)
        self._emitted_samples = 0
        return piece
