from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import lightning as L
import torch
from torch.utils.data import DataLoader

from gtcrn_framework.data import AudioPairDataset, collate_audio_batch
from gtcrn_framework.engine.scheduler import build_scheduler
from gtcrn_framework.evaluation import compute_basic_metrics
from gtcrn_framework.losses import HybridLoss
from gtcrn_framework.models import GTCRN
from gtcrn_framework.utils import AudioConfig, istft


class GTCRNLightningModule(L.LightningModule):
    def __init__(
        self,
        audio_config: dict[str, Any] | None = None,
        optimizer_config: dict[str, Any] | None = None,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.model = GTCRN()
        self.audio_config_dict = audio_config or {
            'sample_rate': 16000,
            'n_fft': 512,
            'hop_length': 256,
            'win_length': 512,
        }
        self.optimizer_config = optimizer_config or {'lr': 1e-3, 'weight_decay': 0.0}
        self.scheduler_config = scheduler_config
        self.criterion = HybridLoss(
            n_fft=int(self.audio_config_dict.get('n_fft', 512)),
            hop_length=int(self.audio_config_dict.get('hop_length', 256)),
            win_length=int(self.audio_config_dict.get('win_length', 512)),
        )
        self.audio_config = AudioConfig(**self.audio_config_dict)
        self._train_loss_sum = 0.0
        self._train_loss_count = 0
        self.save_hyperparameters(ignore=['model', 'criterion'])

    def on_train_epoch_start(self) -> None:
        self._train_loss_sum = 0.0
        self._train_loss_count = 0

    def current_epoch_train_loss(self) -> float:
        return self._train_loss_sum / max(self._train_loss_count, 1)

    def forward(self, noisy_spec: torch.Tensor) -> torch.Tensor:
        return self.model(noisy_spec)

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        prediction = self(batch['noisy_spec'])
        loss = self.criterion(prediction, batch['clean_spec'])
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self._train_loss_sum += float(loss.detach().cpu())
        self._train_loss_count += 1
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> dict[str, torch.Tensor]:
        prediction = self(batch['noisy_spec'])
        loss = self.criterion(prediction, batch['clean_spec'])
        pred_waveform = istft(prediction, self.audio_config, length=batch['clean_waveform'].shape[-1])
        metrics = compute_basic_metrics(pred_waveform, batch['clean_waveform'], audio_config=self.audio_config)
        si_snr = torch.as_tensor(metrics['si_snr'], device=loss.device, dtype=loss.dtype)
        stft_l1 = torch.as_tensor(metrics['stft_l1'], device=loss.device, dtype=loss.dtype)
        self.log('valid_loss', loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('valid_si_snr', si_snr, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log('valid_stft_l1', stft_l1, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)
        return {'valid_loss': loss, 'valid_si_snr': si_snr, 'valid_stft_l1': stft_l1}

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=float(self.optimizer_config['lr']),
            weight_decay=float(self.optimizer_config.get('weight_decay', 0.0)),
        )
        scheduler = build_scheduler(optimizer, self.scheduler_config)
        if scheduler is None:
            return optimizer
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}


class GTCRNDataModule(L.LightningDataModule):
    def __init__(self, dataset_config: dict[str, Any], loader_config: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.dataset_config = dataset_config
        self.loader_config = loader_config or {}
        self.train_dataset: AudioPairDataset | None = None
        self.valid_dataset: AudioPairDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        audio_cfg = {
            'sample_rate': self.dataset_config.get('sample_rate', 16000),
            'n_fft': self.dataset_config.get('n_fft', 512),
            'hop_length': self.dataset_config.get('hop_length', 256),
            'win_length': self.dataset_config.get('win_length', 512),
        }
        if stage in {None, 'fit'}:
            self.train_dataset = AudioPairDataset(**self.dataset_config['train'], **audio_cfg)
            self.valid_dataset = AudioPairDataset(**self.dataset_config['valid'], **audio_cfg)

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            self.setup('fit')
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            collate_fn=collate_audio_batch,
            **self.loader_config,
        )

    def val_dataloader(self) -> DataLoader:
        if self.valid_dataset is None:
            self.setup('fit')
        return DataLoader(
            self.valid_dataset,
            shuffle=False,
            collate_fn=collate_audio_batch,
            **self.loader_config,
        )


def _resolve_accelerator(requested_device: str) -> str:
    if requested_device == 'cpu':
        return 'cpu'
    if requested_device.startswith('cuda') or requested_device == 'gpu':
        return 'gpu' if torch.cuda.is_available() else 'cpu'
    return 'auto'


def build_lightning_trainer_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    trainer_cfg = config.get('trainer', {})
    requested_device = str(config.get('device', 'cpu'))
    accelerator = _resolve_accelerator(requested_device)
    precision = '16-mixed' if bool(trainer_cfg.get('amp', False)) and accelerator == 'gpu' else '32-true'
    kwargs: dict[str, Any] = {
        'max_epochs': int(trainer_cfg.get('epochs', 1)),
        'accelerator': accelerator,
        'devices': 1,
        'precision': precision,
        'gradient_clip_val': float(trainer_cfg.get('grad_clip', 0.0) or 0.0),
        'default_root_dir': str(Path(trainer_cfg.get('checkpoint_dir', 'checkpoints/default'))),
        'enable_checkpointing': False,
        'logger': False,
        'enable_progress_bar': False,
        'num_sanity_val_steps': 0,
    }
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    distributed_cfg = config.get('distributed') or {}
    if bool(distributed_cfg.get('enabled', False)) or world_size > 1:
        kwargs['strategy'] = 'ddp'
    return kwargs
