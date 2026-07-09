from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from gtcrn_framework.utils.audio import AudioConfig, load_audio, stft


class AudioPairDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        noisy_dir: str | Path,
        clean_dir: str | Path,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 256,
        win_length: int = 512,
    ) -> None:
        self.noisy_dir = Path(noisy_dir)
        self.clean_dir = Path(clean_dir)
        self.audio_config = AudioConfig(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
        )
        self.pairs = self._scan_pairs()
        if not self.pairs:
            raise ValueError(f"No paired wav files found under {self.noisy_dir} and {self.clean_dir}")

    def _scan_pairs(self) -> list[tuple[str, Path, Path]]:
        noisy_files = {path.stem: path for path in sorted(self.noisy_dir.glob('*.wav'))}
        clean_files = {path.stem: path for path in sorted(self.clean_dir.glob('*.wav'))}
        shared_ids = sorted(set(noisy_files) & set(clean_files))
        return [(item_id, noisy_files[item_id], clean_files[item_id]) for item_id in shared_ids]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item_id, noisy_path, clean_path = self.pairs[index]
        noisy_waveform = load_audio(noisy_path, self.audio_config.sample_rate)
        clean_waveform = load_audio(clean_path, self.audio_config.sample_rate)
        length = min(noisy_waveform.shape[0], clean_waveform.shape[0])
        noisy_waveform = noisy_waveform[:length]
        clean_waveform = clean_waveform[:length]
        noisy_spec = stft(noisy_waveform, self.audio_config)
        clean_spec = stft(clean_waveform, self.audio_config)
        return {
            'id': item_id,
            'noisy_waveform': noisy_waveform,
            'clean_waveform': clean_waveform,
            'noisy_spec': noisy_spec,
            'clean_spec': clean_spec,
            'length': length,
        }


def collate_audio_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [item['id'] for item in batch]
    lengths = torch.tensor([item['length'] for item in batch], dtype=torch.long)
    noisy_waveforms = torch.nn.utils.rnn.pad_sequence([item['noisy_waveform'] for item in batch], batch_first=True)
    clean_waveforms = torch.nn.utils.rnn.pad_sequence([item['clean_waveform'] for item in batch], batch_first=True)
    noisy_specs = torch.stack([item['noisy_spec'] for item in batch], dim=0)
    clean_specs = torch.stack([item['clean_spec'] for item in batch], dim=0)
    return {
        'id': ids,
        'lengths': lengths,
        'noisy_waveform': noisy_waveforms,
        'clean_waveform': clean_waveforms,
        'noisy_spec': noisy_specs,
        'clean_spec': clean_specs,
    }
