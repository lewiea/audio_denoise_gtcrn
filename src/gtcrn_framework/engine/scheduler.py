from __future__ import annotations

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
    raise ValueError(f'Unsupported scheduler: {name}')
