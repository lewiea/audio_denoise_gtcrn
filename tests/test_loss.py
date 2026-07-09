import torch

from gtcrn_framework.losses.hybrid import HybridLoss


def test_hybrid_loss_returns_scalar_and_backward():
    pred = torch.randn(2, 257, 17, 2, requires_grad=True)
    target = torch.randn(2, 257, 17, 2)

    criterion = HybridLoss()
    loss = criterion(pred, target)
    loss.backward()

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert pred.grad is not None
