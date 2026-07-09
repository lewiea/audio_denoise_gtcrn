from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .distributed import unwrap_model


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    if not state_dict or not all(key.startswith('module.') for key in state_dict):
        return state_dict
    return {key.removeprefix('module.'): value for key, value in state_dict.items()}


def save_checkpoint(
    checkpoint_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_metrics: dict[str, float],
    valid_metrics: dict[str, float],
    best_loss: float,
    config: dict[str, Any] | None = None,
) -> None:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'model': unwrap_model(model).state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'train_metrics': train_metrics,
        'valid_metrics': valid_metrics,
        'best_loss': best_loss,
        'config': config or {},
    }
    torch.save(payload, checkpoint_path)


def load_checkpoint(
    checkpoint_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = 'cpu',
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    unwrap_model(model).load_state_dict(_strip_module_prefix(state_dict))
    if optimizer is not None and isinstance(checkpoint, dict) and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    return checkpoint
