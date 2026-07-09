import os
from pathlib import Path

import torch
from torch.utils.data import TensorDataset
from torch.utils.data.distributed import DistributedSampler

from gtcrn_framework.engine.checkpoint import load_checkpoint, save_checkpoint
from gtcrn_framework.engine.distributed import (
    DistributedContext,
    build_distributed_sampler,
    get_device_for_context,
    is_main_process,
    unwrap_model,
)


def test_distributed_context_defaults_to_single_process_cpu_when_disabled(monkeypatch):
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)

    ctx = DistributedContext.from_config({"enabled": False}, requested_device="cpu")

    assert ctx.enabled is False
    assert ctx.rank == 0
    assert ctx.local_rank == 0
    assert ctx.world_size == 1
    assert ctx.is_main is True
    assert get_device_for_context(ctx, "cpu") == torch.device("cpu")


def test_distributed_context_reads_torchrun_environment_without_initializing(monkeypatch):
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "1")

    ctx = DistributedContext.from_config(
        {"enabled": True, "backend": "gloo", "init_method": "env://"},
        requested_device="cpu",
        initialize=False,
    )

    assert ctx.enabled is True
    assert ctx.backend == "gloo"
    assert ctx.init_method == "env://"
    assert ctx.rank == 2
    assert ctx.local_rank == 1
    assert ctx.world_size == 4
    assert ctx.is_main is False


def test_build_distributed_sampler_only_for_distributed_training():
    dataset = TensorDataset(torch.arange(8))
    single = DistributedContext(enabled=False, rank=0, local_rank=0, world_size=1, backend="gloo", init_method="env://")
    distributed = DistributedContext(enabled=True, rank=1, local_rank=1, world_size=2, backend="gloo", init_method="env://")

    assert build_distributed_sampler(dataset, single, shuffle=True) is None

    sampler = build_distributed_sampler(dataset, distributed, shuffle=True)

    assert isinstance(sampler, DistributedSampler)
    assert sampler.num_replicas == 2
    assert sampler.rank == 1
    assert sampler.shuffle is True


def test_is_main_process_and_unwrap_model_handle_wrapped_modules():
    model = torch.nn.Linear(2, 1)

    class Wrapper(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

    assert is_main_process(DistributedContext(enabled=False, rank=0, local_rank=0, world_size=1, backend="gloo", init_method="env://")) is True
    assert is_main_process(DistributedContext(enabled=True, rank=1, local_rank=1, world_size=2, backend="gloo", init_method="env://")) is False
    assert unwrap_model(Wrapper(model)) is model


def test_checkpoint_load_accepts_module_prefixed_ddp_state_dict(tmp_path: Path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    path = tmp_path / "ddp.pt"
    module_state = {f"module.{key}": value.clone() for key, value in model.state_dict().items()}
    torch.save({"model": module_state, "optimizer": optimizer.state_dict(), "epoch": 3, "best_loss": 1.5}, path)

    restored_model = torch.nn.Linear(2, 1)
    restored = load_checkpoint(path, model=restored_model, map_location="cpu")

    assert restored["epoch"] == 3
    for key, value in model.state_dict().items():
        assert torch.equal(restored_model.state_dict()[key], value)


def test_save_checkpoint_unwraps_wrapped_model_before_serializing(tmp_path: Path):
    model = torch.nn.Linear(2, 1)

    class Wrapper(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    path = tmp_path / "wrapped.pt"

    save_checkpoint(
        checkpoint_path=path,
        model=Wrapper(model),
        optimizer=optimizer,
        epoch=1,
        train_metrics={"loss": 1.0},
        valid_metrics={"loss": 1.0},
        best_loss=1.0,
    )

    payload = torch.load(path, map_location="cpu")
    assert all(not key.startswith("module.") for key in payload["model"].keys())
