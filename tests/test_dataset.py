from pathlib import Path

import numpy as np
import soundfile as sf

from gtcrn_framework.data.dataset import AudioPairDataset


def test_audio_pair_dataset_loads_and_returns_stft_pair(tmp_path: Path):
    sample_rate = 16000
    seconds = 0.25
    t = np.linspace(0.0, seconds, int(sample_rate * seconds), endpoint=False, dtype=np.float32)
    clean = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    noisy = clean + 0.01 * np.random.randn(*clean.shape).astype(np.float32)

    clean_dir = tmp_path / "clean"
    noisy_dir = tmp_path / "noisy"
    clean_dir.mkdir()
    noisy_dir.mkdir()

    sf.write(clean_dir / "a.wav", clean, sample_rate)
    sf.write(noisy_dir / "a.wav", noisy, sample_rate)

    dataset = AudioPairDataset(noisy_dir=noisy_dir, clean_dir=clean_dir, sample_rate=sample_rate)
    sample = dataset[0]

    assert sample["noisy_waveform"].shape == sample["clean_waveform"].shape
    assert sample["noisy_spec"].shape[-1] == 2
    assert sample["clean_spec"].shape == sample["noisy_spec"].shape
    assert sample["id"] == "a"
