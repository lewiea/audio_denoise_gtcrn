from __future__ import annotations

import contextlib

import torch
from torch.utils.data import DataLoader

from gtcrn_framework.evaluation import compute_basic_metrics
from gtcrn_framework.utils import AudioConfig, istft


def _move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def _build_autocast(device: torch.device, amp_enabled: bool):
    enabled = amp_enabled and device.type == 'cuda'
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled) if device.type in {'cuda', 'cpu'} else contextlib.nullcontext()


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float | None = 5.0,
    amp_enabled: bool = False,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_batches = 0
    scaler = scaler or torch.amp.GradScaler('cuda', enabled=False)

    for batch in loader:
        batch = _move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with _build_autocast(device, amp_enabled):
            prediction = model(batch['noisy_spec'])
            loss = criterion(prediction, batch['clean_spec'])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        total_batches += 1

    return {'loss': total_loss / max(total_batches, 1)}


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    audio_config: AudioConfig | None = None,
    amp_enabled: bool = False,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    total_si_snr = 0.0
    total_stft_l1 = 0.0
    audio_config = audio_config or AudioConfig()

    for batch in loader:
        batch = _move_batch_to_device(batch, device)
        with _build_autocast(device, amp_enabled):
            prediction = model(batch['noisy_spec'])
            loss = criterion(prediction, batch['clean_spec'])
        pred_waveform = istft(prediction, audio_config, length=batch['clean_waveform'].shape[-1])
        clean_waveform = batch['clean_waveform']
        metrics = compute_basic_metrics(pred_waveform, clean_waveform, audio_config=audio_config)
        total_loss += loss.item()
        total_si_snr += float(metrics['si_snr'])
        total_stft_l1 += float(metrics['stft_l1'])
        total_batches += 1

    denom = max(total_batches, 1)
    return {
        'loss': total_loss / denom,
        'si_snr': total_si_snr / denom,
        'stft_l1': total_stft_l1 / denom,
    }
