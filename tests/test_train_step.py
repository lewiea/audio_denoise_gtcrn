from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from gtcrn_framework.data.dataset import AudioPairDataset, collate_audio_batch
from gtcrn_framework.engine.trainer import train_one_epoch
from gtcrn_framework.losses.hybrid import HybridLoss
from gtcrn_framework.models.gtcrn import GTCRN


def test_train_one_epoch_runs_on_tiny_dataset(tmp_path: Path):
    sample_rate = 16000
    clean_dir = tmp_path / "clean"
    noisy_dir = tmp_path / "noisy"
    clean_dir.mkdir()
    noisy_dir.mkdir()

    for idx, freq in enumerate((220, 330), start=1):
        t = np.linspace(0.0, 0.25, int(sample_rate * 0.25), endpoint=False, dtype=np.float32)
        clean = 0.15 * np.sin(2 * np.pi * freq * t).astype(np.float32)
        noisy = clean + 0.01 * np.random.randn(*clean.shape).astype(np.float32)
        sf.write(clean_dir / f"{idx}.wav", clean, sample_rate)
        sf.write(noisy_dir / f"{idx}.wav", noisy, sample_rate)

    dataset = AudioPairDataset(noisy_dir=noisy_dir, clean_dir=clean_dir, sample_rate=sample_rate)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_audio_batch)

    model = GTCRN()
    criterion = HybridLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    metrics = train_one_epoch(model=model, loader=loader, criterion=criterion, optimizer=optimizer, device=torch.device("cpu"))

    assert "loss" in metrics
    assert metrics["loss"] > 0
