from __future__ import annotations

import math

import torch


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict | None):
    if not config:
        return None

    name = str(config.get('name', 'none')).lower()
    if name in {'none', '', 'null'}:
        return None
    if name == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(config.get('step_size', 1)),
            gamma=float(config.get('gamma', 0.5)),
        )
    if name == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(config.get('t_max', 10)),
            eta_min=float(config.get('eta_min', 0.0)),
        )
    if name == 'warmup_cosine':
        total_epochs = int(config['total_epochs'])
        warmup_epochs = int(config.get('warmup_epochs', 0))
        min_lr_ratio = float(config.get('min_lr_ratio', 0.01))
        if not 0 <= warmup_epochs < total_epochs:
            raise ValueError('warmup_epochs must satisfy 0 <= warmup_epochs < total_epochs')
        if not 0 <= min_lr_ratio <= 1:
            raise ValueError('min_lr_ratio must be in [0, 1]')

        def lr_multiplier(epoch: int) -> float:
            if warmup_epochs and epoch < warmup_epochs:
                return max((epoch + 1) / warmup_epochs, min_lr_ratio)
            cosine_epoch = epoch - warmup_epochs
            cosine_total = max(total_epochs - warmup_epochs - 1, 1)
            progress = min(max(cosine_epoch / cosine_total, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    raise ValueError(f'Unsupported scheduler: {name}')
