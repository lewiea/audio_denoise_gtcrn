from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gtcrn_framework.data import AudioPairDataset, collate_audio_batch
from gtcrn_framework.engine import (
    DistributedContext,
    EarlyStopping,
    build_distributed_sampler,
    build_scheduler,
    cleanup_distributed,
    get_device_for_context,
    is_main_process,
    load_checkpoint,
    reduce_metrics,
    save_checkpoint,
    train_one_epoch,
    validate_one_epoch,
    wrap_model_for_distributed,
)
from gtcrn_framework.losses import HybridLoss
from gtcrn_framework.models import GTCRN
from gtcrn_framework.utils import AudioConfig, append_metrics_jsonl, create_text_logger, load_yaml_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NullSummaryWriter:
    def add_scalar(self, *args, **kwargs) -> None:
        return None

    def close(self) -> None:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path, default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    set_seed(int(config.get('seed', 42)))
    requested_device = config.get('device', 'cpu')
    dist_ctx = DistributedContext.from_config(config.get('distributed'), requested_device=requested_device)
    device = get_device_for_context(dist_ctx, requested_device)
    main_process = is_main_process(dist_ctx)

    try:
        dataset_cfg = config['dataset']
        audio_cfg = {
            'sample_rate': dataset_cfg.get('sample_rate', 16000),
            'n_fft': dataset_cfg.get('n_fft', 512),
            'hop_length': dataset_cfg.get('hop_length', 256),
            'win_length': dataset_cfg.get('win_length', 512),
        }

        train_ds = AudioPairDataset(**dataset_cfg['train'], **audio_cfg)
        valid_ds = AudioPairDataset(**dataset_cfg['valid'], **audio_cfg)

        loader_cfg = dict(config.get('loader', {}))
        train_sampler = build_distributed_sampler(train_ds, dist_ctx, shuffle=True)
        valid_sampler = build_distributed_sampler(valid_ds, dist_ctx, shuffle=False)
        train_loader = DataLoader(
            train_ds,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            collate_fn=collate_audio_batch,
            **loader_cfg,
        )
        valid_loader = DataLoader(
            valid_ds,
            shuffle=False,
            sampler=valid_sampler,
            collate_fn=collate_audio_batch,
            **loader_cfg,
        )

        model = GTCRN().to(device)
        criterion = HybridLoss(
            n_fft=audio_cfg['n_fft'],
            hop_length=audio_cfg['hop_length'],
            win_length=audio_cfg['win_length'],
        )
        audio_config_obj = AudioConfig(**audio_cfg)
        optimizer_cfg = config['optimizer']
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(optimizer_cfg['lr']),
            weight_decay=float(optimizer_cfg.get('weight_decay', 0.0)),
        )
        scheduler = build_scheduler(optimizer, config.get('scheduler'))
        model = wrap_model_for_distributed(model, dist_ctx, device)

        trainer_cfg = config.get('trainer', {})
        epochs = int(trainer_cfg.get('epochs', 1))
        grad_clip = trainer_cfg.get('grad_clip', 5.0)
        checkpoint_dir = Path(trainer_cfg.get('checkpoint_dir', 'checkpoints/default'))
        log_dir = Path(trainer_cfg.get('log_dir', checkpoint_dir / 'logs'))
        metrics_path = log_dir / 'metrics.jsonl'

        logger = None
        writer: SummaryWriter | NullSummaryWriter
        if main_process:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)
            logger = create_text_logger(log_dir / 'train.log', logger_name='gtcrn-train')
            writer = SummaryWriter(log_dir=log_dir / 'tensorboard')
        else:
            writer = NullSummaryWriter()

        start_epoch = 1
        best_loss = float('inf')
        amp_enabled = bool(trainer_cfg.get('amp', False))
        scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled and device.type == 'cuda')
        early_stopping_cfg = trainer_cfg.get('early_stopping', {}) or {}
        early_stopper = None
        if early_stopping_cfg.get('enabled', False):
            early_stopper = EarlyStopping(
                patience=int(early_stopping_cfg.get('patience', 3)),
                min_delta=float(early_stopping_cfg.get('min_delta', 0.0)),
            )
        resume_path = args.resume or trainer_cfg.get('resume_from')
        if resume_path:
            restored = load_checkpoint(resume_path, model=model, optimizer=optimizer, map_location=device)
            start_epoch = int(restored.get('epoch', 0)) + 1
            best_loss = float(restored.get('best_loss', float('inf')))
            if early_stopper is not None:
                early_stopper.best_value = best_loss
            if logger is not None:
                logger.info('Resumed from %s at epoch=%s best_loss=%.6f', resume_path, start_epoch - 1, best_loss)

        for epoch in range(start_epoch, epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, grad_clip=grad_clip, amp_enabled=amp_enabled, scaler=scaler)
            valid_metrics = validate_one_epoch(model, valid_loader, criterion, device, audio_config=audio_config_obj, amp_enabled=amp_enabled)
            train_metrics = reduce_metrics(train_metrics, dist_ctx)
            valid_metrics = reduce_metrics(valid_metrics, dist_ctx)
            if scheduler is not None:
                scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            summary = (
                f"epoch={epoch} train_loss={train_metrics['loss']:.4f} "
                f"valid_loss={valid_metrics['loss']:.4f} si_snr={valid_metrics['si_snr']:.4f} "
                f"stft_l1={valid_metrics['stft_l1']:.4f} lr={current_lr:.6f}"
            )
            if main_process:
                print(summary)
                if logger is not None:
                    logger.info(summary)
                append_metrics_jsonl(metrics_path, {'epoch': epoch, 'lr': current_lr, 'train': train_metrics, 'valid': valid_metrics})
                writer.add_scalar('train/loss', train_metrics['loss'], epoch)
                writer.add_scalar('valid/loss', valid_metrics['loss'], epoch)
                writer.add_scalar('valid/si_snr', valid_metrics['si_snr'], epoch)
                writer.add_scalar('valid/stft_l1', valid_metrics['stft_l1'], epoch)
                writer.add_scalar('optimizer/lr', current_lr, epoch)

                save_checkpoint(
                    checkpoint_path=checkpoint_dir / 'last.pt',
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    train_metrics=train_metrics,
                    valid_metrics=valid_metrics,
                    best_loss=best_loss,
                    config=config,
                )

                if valid_metrics['loss'] < best_loss:
                    best_loss = valid_metrics['loss']
                    save_checkpoint(
                        checkpoint_path=checkpoint_dir / 'best.pt',
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        train_metrics=train_metrics,
                        valid_metrics=valid_metrics,
                        best_loss=best_loss,
                        config=config,
                    )

            if early_stopper is not None and early_stopper.step(valid_metrics['loss']):
                if logger is not None:
                    logger.info('Early stopping triggered at epoch=%s', epoch)
                break

        writer.close()
    finally:
        cleanup_distributed(dist_ctx)


if __name__ == '__main__':
    main()
