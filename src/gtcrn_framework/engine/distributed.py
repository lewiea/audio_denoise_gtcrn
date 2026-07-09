from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    backend: str
    init_method: str

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any] | None,
        requested_device: str | torch.device = 'cpu',
        initialize: bool = True,
    ) -> 'DistributedContext':
        config = config or {}
        world_size = int(os.environ.get('WORLD_SIZE', config.get('world_size', 1)))
        rank = int(os.environ.get('RANK', config.get('rank', 0)))
        local_rank = int(os.environ.get('LOCAL_RANK', config.get('local_rank', 0)))
        enabled = bool(config.get('enabled', False)) or world_size > 1
        configured_backend = config.get('backend')
        backend = _default_backend(requested_device) if configured_backend in {None, 'auto'} else str(configured_backend)
        init_method = str(config.get('init_method', 'env://'))

        ctx = cls(
            enabled=enabled,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            backend=backend,
            init_method=init_method,
        )
        if initialize and ctx.enabled and not dist.is_initialized():
            dist.init_process_group(backend=ctx.backend, init_method=ctx.init_method, rank=ctx.rank, world_size=ctx.world_size)
        return ctx


def _default_backend(requested_device: str | torch.device) -> str:
    device = torch.device(requested_device)
    return 'nccl' if device.type == 'cuda' and torch.cuda.is_available() else 'gloo'


def get_device_for_context(ctx: DistributedContext, requested_device: str | torch.device) -> torch.device:
    device = torch.device(requested_device)
    if ctx.enabled and device.type == 'cuda':
        torch.cuda.set_device(ctx.local_rank)
        return torch.device('cuda', ctx.local_rank)
    return device


def build_distributed_sampler(dataset: Dataset, ctx: DistributedContext, shuffle: bool) -> DistributedSampler | None:
    if not ctx.enabled:
        return None
    return DistributedSampler(dataset, num_replicas=ctx.world_size, rank=ctx.rank, shuffle=shuffle)


def wrap_model_for_distributed(model: torch.nn.Module, ctx: DistributedContext, device: torch.device) -> torch.nn.Module:
    if not ctx.enabled:
        return model
    if device.type == 'cuda':
        return DistributedDataParallel(model, device_ids=[ctx.local_rank], output_device=ctx.local_rank)
    return DistributedDataParallel(model)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, 'module') else model


def is_main_process(ctx: DistributedContext | None = None) -> bool:
    if ctx is not None:
        return ctx.is_main
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def reduce_metrics(metrics: dict[str, float], ctx: DistributedContext) -> dict[str, float]:
    if not ctx.enabled or not dist.is_initialized():
        return metrics
    reduced: dict[str, float] = {}
    for key, value in metrics.items():
        tensor = torch.tensor(float(value), dtype=torch.float64)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        reduced[key] = float((tensor / ctx.world_size).item())
    return reduced


def cleanup_distributed(ctx: DistributedContext) -> None:
    if ctx.enabled and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
