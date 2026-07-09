import torch

from gtcrn_framework.engine.callbacks import EarlyStopping
from gtcrn_framework.engine.scheduler import build_scheduler
from gtcrn_framework.evaluation.metrics import compute_basic_metrics
from gtcrn_framework.models.gtcrn import GTCRN


def test_early_stopping_triggers_after_patience_exhausted():
    stopper = EarlyStopping(patience=2, min_delta=0.0)

    assert stopper.step(1.0) is False
    assert stopper.step(1.1) is False
    assert stopper.step(1.2) is True


def test_build_scheduler_returns_configured_scheduler():
    model = GTCRN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = build_scheduler(optimizer, {'name': 'step', 'step_size': 1, 'gamma': 0.5})

    assert scheduler is not None
    before = optimizer.param_groups[0]['lr']
    scheduler.step()
    after = optimizer.param_groups[0]['lr']
    assert after < before


def test_compute_basic_metrics_exposes_si_snr_and_stft_l1():
    pred = torch.randn(2, 1600)
    target = torch.randn(2, 1600)

    metrics = compute_basic_metrics(pred, target)

    assert 'si_snr' in metrics
    assert 'stft_l1' in metrics
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values() if v is not None)
