import torch

from gtcrn_framework.models.gtcrn import GTCRN


def test_gtcrn_forward_preserves_stft_shape():
    model = GTCRN().eval()
    spec = torch.randn(2, 257, 21, 2)

    with torch.no_grad():
        enhanced = model(spec)

    assert enhanced.shape == spec.shape
    assert torch.isfinite(enhanced).all()


def test_gtcrn_contains_small_number_of_parameters():
    model = GTCRN()
    n_params = sum(p.numel() for p in model.parameters())

    assert n_params < 100_000
