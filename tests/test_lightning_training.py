from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from gtcrn_framework.engine.lightning import GTCRNDataModule, GTCRNLightningModule, build_lightning_trainer_kwargs


class TinySpecDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        return {
            'noisy_spec': torch.randn(257, 13, 2, generator=generator),
            'clean_spec': torch.randn(257, 13, 2, generator=generator),
            'clean_waveform': torch.randn(3200, generator=generator),
        }


def test_lightning_module_runs_training_and_validation_steps():
    module = GTCRNLightningModule(
        audio_config={'sample_rate': 16000, 'n_fft': 512, 'hop_length': 256, 'win_length': 512},
        optimizer_config={'lr': 0.001, 'weight_decay': 0.0},
        scheduler_config=None,
    )
    batch = next(iter(DataLoader(TinySpecDataset(), batch_size=1)))

    train_loss = module.training_step(batch, 0)
    valid_metrics = module.validation_step(batch, 0)

    assert train_loss.ndim == 0
    assert set(valid_metrics) == {'valid_loss', 'valid_si_snr', 'valid_stft_l1'}
    assert valid_metrics['valid_loss'].ndim == 0


def test_datamodule_builds_project_dataloaders(tmp_path: Path):
    train_noisy = tmp_path / 'train' / 'noisy'
    train_clean = tmp_path / 'train' / 'clean'
    valid_noisy = tmp_path / 'valid' / 'noisy'
    valid_clean = tmp_path / 'valid' / 'clean'
    for directory in [train_noisy, train_clean, valid_noisy, valid_clean]:
        directory.mkdir(parents=True)

    import numpy as np
    import soundfile as sf

    sr = 16000
    waveform = np.zeros(1600, dtype=np.float32)
    for noisy_dir, clean_dir, name in [(train_noisy, train_clean, 'a'), (valid_noisy, valid_clean, 'b')]:
        sf.write(noisy_dir / f'{name}.wav', waveform, sr)
        sf.write(clean_dir / f'{name}.wav', waveform, sr)

    datamodule = GTCRNDataModule(
        dataset_config={
            'train': {'noisy_dir': str(train_noisy), 'clean_dir': str(train_clean)},
            'valid': {'noisy_dir': str(valid_noisy), 'clean_dir': str(valid_clean)},
            'sample_rate': 16000,
            'n_fft': 512,
            'hop_length': 256,
            'win_length': 512,
        },
        loader_config={'batch_size': 1, 'num_workers': 0},
    )
    datamodule.setup('fit')

    assert len(datamodule.train_dataloader()) == 1
    assert len(datamodule.val_dataloader()) == 1


def test_build_lightning_trainer_kwargs_maps_legacy_config(tmp_path: Path):
    kwargs = build_lightning_trainer_kwargs(
        {
            'device': 'cpu',
            'trainer': {
                'epochs': 3,
                'grad_clip': 0.5,
                'amp': False,
                'checkpoint_dir': str(tmp_path / 'ckpt'),
                'log_dir': str(tmp_path / 'logs'),
            },
            'distributed': {'enabled': False, 'backend': 'auto'},
        }
    )

    assert kwargs['max_epochs'] == 3
    assert kwargs['accelerator'] == 'cpu'
    assert kwargs['devices'] == 1
    assert kwargs['gradient_clip_val'] == 0.5
    assert kwargs['default_root_dir'] == str(tmp_path / 'ckpt')
