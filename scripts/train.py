from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping as LightningEarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gtcrn_framework.engine import GTCRNDataModule, GTCRNLightningModule, build_lightning_trainer_kwargs, load_checkpoint, save_checkpoint
from gtcrn_framework.utils import append_metrics_jsonl, create_text_logger, load_yaml_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LegacyArtifactCallback(Callback):
    def __init__(self, config: dict, checkpoint_dir: Path, log_dir: Path) -> None:
        super().__init__()
        self.config = config
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        self.metrics_path = log_dir / 'metrics.jsonl'
        self.logger = create_text_logger(log_dir / 'train.log', logger_name='gtcrn-train-lightning')
        self.best_loss = float('inf')
        self.last_train_loss = 0.0
        self._train_loss_sum = 0.0
        self._train_loss_count = 0

    def state_dict(self) -> dict:
        return {'best_loss': self.best_loss}

    def load_state_dict(self, state_dict: dict) -> None:
        self.best_loss = float(state_dict.get('best_loss', float('inf')))

    @staticmethod
    def _metric_value(metrics: dict, key: str, default: float = 0.0) -> float:
        value = metrics.get(key, default)
        if torch.is_tensor(value):
            return float(value.detach().cpu())
        return float(value)

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: GTCRNLightningModule) -> None:
        self._train_loss_sum = 0.0
        self._train_loss_count = 0

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: GTCRNLightningModule) -> None:
        if trainer.is_global_zero:
            self.last_train_loss = pl_module.current_epoch_train_loss()

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: GTCRNLightningModule) -> None:
        if not trainer.is_global_zero:
            return
        epoch = int(trainer.current_epoch) + 1
        metrics = trainer.callback_metrics
        train_loss = pl_module.current_epoch_train_loss()
        valid_loss = self._metric_value(metrics, 'valid_loss')
        si_snr = self._metric_value(metrics, 'valid_si_snr')
        stft_l1 = self._metric_value(metrics, 'valid_stft_l1')
        current_lr = float(trainer.optimizers[0].param_groups[0]['lr']) if trainer.optimizers else 0.0
        train_metrics = {'loss': train_loss}
        valid_metrics = {'loss': valid_loss, 'si_snr': si_snr, 'stft_l1': stft_l1}
        summary = (
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"valid_loss={valid_loss:.4f} si_snr={si_snr:.4f} "
            f"stft_l1={stft_l1:.4f} lr={current_lr:.6f}"
        )
        print(summary)
        self.logger.info(summary)
        append_metrics_jsonl(self.metrics_path, {'epoch': epoch, 'lr': current_lr, 'train': train_metrics, 'valid': valid_metrics})
        optimizer = trainer.optimizers[0] if trainer.optimizers else torch.optim.Adam(pl_module.parameters(), lr=0.0)
        is_best = valid_loss < self.best_loss
        self.best_loss = min(self.best_loss, valid_loss)
        save_checkpoint(
            checkpoint_path=self.checkpoint_dir / 'last.pt',
            model=pl_module.model,
            optimizer=optimizer,
            epoch=epoch,
            train_metrics=train_metrics,
            valid_metrics=valid_metrics,
            best_loss=self.best_loss,
            config=self.config,
        )
        if is_best:
            save_checkpoint(
                checkpoint_path=self.checkpoint_dir / 'best.pt',
                model=pl_module.model,
                optimizer=optimizer,
                epoch=epoch,
                train_metrics=train_metrics,
                valid_metrics=valid_metrics,
                best_loss=self.best_loss,
                config=self.config,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path, default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    set_seed(int(config.get('seed', 42)))
    L.seed_everything(int(config.get('seed', 42)), workers=True)

    dataset_cfg = config['dataset']
    audio_cfg = {
        'sample_rate': dataset_cfg.get('sample_rate', 16000),
        'n_fft': dataset_cfg.get('n_fft', 512),
        'hop_length': dataset_cfg.get('hop_length', 256),
        'win_length': dataset_cfg.get('win_length', 512),
        'center': dataset_cfg.get('center', True),
        'pad_mode': dataset_cfg.get('pad_mode', 'reflect'),
        'window_periodic': dataset_cfg.get('window_periodic', True),
    }
    if 'audio' in config:
        conflicting = {
            key: (audio_cfg.get(key), config['audio'].get(key))
            for key in audio_cfg
            if key in config['audio'] and audio_cfg.get(key) != config['audio'].get(key)
        }
        if conflicting:
            raise ValueError(f'dataset/audio STFT settings disagree: {conflicting}')

    scheduler_cfg = dict(config.get('scheduler') or {})
    if str(scheduler_cfg.get('name', '')).lower() == 'warmup_cosine':
        trainer_epochs = int(config.get('trainer', {}).get('epochs', 1))
        configured_epochs = int(scheduler_cfg.get('total_epochs', trainer_epochs))
        if configured_epochs != trainer_epochs:
            raise ValueError(
                f'scheduler.total_epochs={configured_epochs} must match trainer.epochs={trainer_epochs}'
            )
        scheduler_cfg['total_epochs'] = trainer_epochs
    datamodule = GTCRNDataModule(dataset_config=dataset_cfg, loader_config=dict(config.get('loader', {})))
    module = GTCRNLightningModule(
        audio_config=audio_cfg,
        model_config=config.get('model'),
        loss_config=config.get('loss'),
        optimizer_config=config['optimizer'],
        scheduler_config=scheduler_cfg,
    )

    trainer_cfg = config.get('trainer', {})
    checkpoint_dir = Path(trainer_cfg.get('checkpoint_dir', 'checkpoints/default'))
    log_dir = Path(trainer_cfg.get('log_dir', checkpoint_dir / 'logs'))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    callbacks: list[Callback] = [
        LegacyArtifactCallback(config=config, checkpoint_dir=checkpoint_dir, log_dir=log_dir),
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename='candidate-{epoch:03d}-{valid_loss:.4f}',
            monitor='valid_loss',
            mode='min',
            save_top_k=int(trainer_cfg.get('candidate_checkpoints', 3)),
            save_last=True,
            auto_insert_metric_name=False,
        ),
    ]
    early_stopping_cfg = trainer_cfg.get('early_stopping', {}) or {}
    if early_stopping_cfg.get('enabled', False):
        callbacks.append(
            LightningEarlyStopping(
                monitor='valid_loss',
                mode='min',
                patience=int(early_stopping_cfg.get('patience', 3)),
                min_delta=float(early_stopping_cfg.get('min_delta', 0.0)),
            )
        )

    trainer_kwargs = build_lightning_trainer_kwargs(config)
    trainer_kwargs['enable_checkpointing'] = True
    trainer_kwargs['logger'] = TensorBoardLogger(save_dir=str(log_dir), name='tensorboard', version='')
    trainer = L.Trainer(callbacks=callbacks, **trainer_kwargs)

    resume_path = args.resume or trainer_cfg.get('resume_from')
    ckpt_path = None
    if resume_path:
        resume_path = Path(resume_path)
        if resume_path.suffix == '.ckpt':
            ckpt_path = str(resume_path)
        else:
            print(
                f'Loading {resume_path} as a weights-only warm start. '
                'Use last.ckpt to restore optimizer, scheduler, epoch and loss curriculum.'
            )
            load_checkpoint(resume_path, model=module.model, map_location='cpu')

    trainer.fit(module, datamodule=datamodule, ckpt_path=ckpt_path)


if __name__ == '__main__':
    main()
