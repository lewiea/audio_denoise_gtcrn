from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import lightning as L
import torch
from torch.utils.data import DataLoader

from gtcrn_framework.data import AudioPairDataset, DynamicMixDataset, collate_audio_batch
from gtcrn_framework.engine.scheduler import build_scheduler
from gtcrn_framework.evaluation import compute_basic_metrics
from gtcrn_framework.losses import HybridLoss, LowSNRCompositeLoss
from gtcrn_framework.models import GTCRN
from gtcrn_framework.utils import AudioConfig, istft


class GTCRNLightningModule(L.LightningModule):
    def __init__(
        self,
        audio_config: dict[str, Any] | None = None,
        model_config: dict[str, Any] | None = None,
        loss_config: dict[str, Any] | None = None,
        optimizer_config: dict[str, Any] | None = None,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.audio_config_dict = audio_config or {
            'sample_rate': 16000,
            'n_fft': 512,
            'hop_length': 256,
            'win_length': 512,
        }
        self.audio_config = AudioConfig(**self.audio_config_dict)
        resolved_model_config = dict(model_config or {})
        resolved_model_config.setdefault('sample_rate', self.audio_config.sample_rate)
        resolved_model_config.setdefault('n_fft', self.audio_config.n_fft)
        self.model = GTCRN(**resolved_model_config)
        self.optimizer_config = optimizer_config or {'lr': 1e-3, 'weight_decay': 0.0}
        self.scheduler_config = scheduler_config
        resolved_loss_config = dict(loss_config or {})
        loss_name = str(resolved_loss_config.pop('name', 'hybrid')).lower()
        self.auxiliary_config = dict(resolved_loss_config.pop('auxiliary', {}) or {})
        if loss_name in {'low_snr', 'low_snr_composite'}:
            self.criterion: HybridLoss | LowSNRCompositeLoss = LowSNRCompositeLoss(
                audio_config=self.audio_config,
                **resolved_loss_config,
            )
        elif loss_name == 'hybrid':
            if resolved_loss_config:
                raise ValueError(f'Unsupported HybridLoss options: {sorted(resolved_loss_config)}')
            self.criterion = HybridLoss(audio_config=self.audio_config)
        else:
            raise ValueError(f'Unsupported loss: {loss_name}')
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

    def _advanced_loss(
        self,
        prediction: torch.Tensor,
        batch: dict[str, torch.Tensor],
        *,
        return_components: bool,
    ):
        assert isinstance(self.criterion, LowSNRCompositeLoss)
        return self.criterion(
            prediction,
            batch['clean_spec'],
            noisy_stft=batch.get('noisy_spec'),
            clean_waveform=batch.get('clean_waveform'),
            lengths=batch.get('lengths'),
            snr_db=batch.get('snr_db'),
            global_step=int(self.global_step),
            return_components=return_components,
        )

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        if isinstance(self.criterion, LowSNRCompositeLoss):
            fraction = float(self.auxiliary_config.get('fraction', 0.0))
            every_n_steps = max(1, int(self.auxiliary_config.get('every_n_steps', 1)))
            auxiliary_count = min(
                batch['noisy_spec'].shape[0],
                max(1, int(round(batch['noisy_spec'].shape[0] * fraction))),
            ) if fraction > 0 else 0
            use_auxiliary = bool(auxiliary_count and int(self.global_step) % every_n_steps == 0)
            identity_weight = float(self.auxiliary_config.get('identity_weight', 0.0)) if use_auxiliary else 0.0
            noise_weight = float(self.auxiliary_config.get('noise_weight', 0.0)) if use_auxiliary else 0.0

            # One combined forward keeps BatchNorm running statistics aligned
            # with the actual mixture/clean/noise sample proportions. Separate
            # auxiliary forwards would let the final pure-noise pass dominate
            # the running statistics despite its small loss weight.
            model_inputs = [batch['noisy_spec']]
            if identity_weight > 0:
                model_inputs.append(batch['clean_spec'][:auxiliary_count])
            noise_spec = None
            if noise_weight > 0:
                # Dynamic RIR augmentation separates additive noise from
                # reverberant-speech minus dry-target residual. Treating the
                # latter as pure noise would explicitly train away speech.
                if 'noise_spec' in batch:
                    noise_spec = batch['noise_spec'][:auxiliary_count]
                else:
                    noise_spec = (
                        batch['noisy_spec'][:auxiliary_count]
                        - batch['clean_spec'][:auxiliary_count]
                    )
                model_inputs.append(noise_spec)
            combined_prediction = self(torch.cat(model_inputs, dim=0))
            batch_size = batch['noisy_spec'].shape[0]
            prediction = combined_prediction[:batch_size]
            cursor = batch_size

            loss, components = self._advanced_loss(prediction, batch, return_components=True)
            for name, value in components.items():
                self.log(f'train_{name}', value, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)

            if identity_weight > 0:
                identity_batch = {
                    'noisy_spec': batch['clean_spec'][:auxiliary_count],
                    'clean_spec': batch['clean_spec'][:auxiliary_count],
                }
                if 'clean_waveform' in batch:
                    identity_batch['clean_waveform'] = batch['clean_waveform'][:auxiliary_count]
                if 'lengths' in batch:
                    identity_batch['lengths'] = batch['lengths'][:auxiliary_count]
                identity_prediction = combined_prediction[cursor : cursor + auxiliary_count]
                cursor += auxiliary_count
                identity_loss = self._advanced_loss(identity_prediction, identity_batch, return_components=False)
                loss = loss + identity_weight * identity_loss
                self.log('train_identity_loss', identity_loss.detach(), on_step=False, on_epoch=True, sync_dist=True)

            if noise_weight > 0:
                assert noise_spec is not None
                noise_prediction = combined_prediction[cursor : cursor + auxiliary_count]
                noise_loss = self.criterion.noise_only_loss(noise_prediction, noise_spec)
                loss = loss + noise_weight * noise_loss
                self.log('train_noise_only_loss', noise_loss.detach(), on_step=False, on_epoch=True, sync_dist=True)
        else:
            prediction = self(batch['noisy_spec'])
            loss = self.criterion(prediction, batch['clean_spec'])
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self._train_loss_sum += float(loss.detach().cpu())
        self._train_loss_count += 1
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> dict[str, torch.Tensor]:
        prediction = self(batch['noisy_spec'])
        if isinstance(self.criterion, LowSNRCompositeLoss):
            loss = self._advanced_loss(prediction, batch, return_components=False)
        else:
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
        optimizer_name = str(self.optimizer_config.get('name', 'adam')).lower()
        optimizer_class = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}.get(optimizer_name)
        if optimizer_class is None:
            raise ValueError(f'Unsupported optimizer: {optimizer_name}')
        optimizer = optimizer_class(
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
        self.train_dataset: AudioPairDataset | DynamicMixDataset | None = None
        self.valid_dataset: AudioPairDataset | DynamicMixDataset | None = None

    @staticmethod
    def _build_dataset(split_config: dict[str, Any], audio_config: dict[str, Any]):
        resolved = dict(split_config)
        dataset_type = str(resolved.pop('type', 'paired')).lower()
        if dataset_type == 'paired':
            return AudioPairDataset(**resolved, **audio_config)
        if dataset_type in {'dynamic_mix', 'dynamic'}:
            return DynamicMixDataset(**resolved, **audio_config)
        raise ValueError(f'Unsupported dataset type: {dataset_type}')

    def setup(self, stage: str | None = None) -> None:
        audio_cfg = {
            'sample_rate': self.dataset_config.get('sample_rate', 16000),
            'n_fft': self.dataset_config.get('n_fft', 512),
            'hop_length': self.dataset_config.get('hop_length', 256),
            'win_length': self.dataset_config.get('win_length', 512),
            'center': self.dataset_config.get('center', True),
            'pad_mode': self.dataset_config.get('pad_mode', 'reflect'),
            'window_periodic': self.dataset_config.get('window_periodic', True),
        }
        if stage in {None, 'fit'}:
            self.train_dataset = self._build_dataset(self.dataset_config['train'], audio_cfg)
            self.valid_dataset = self._build_dataset(self.dataset_config['valid'], audio_cfg)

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
