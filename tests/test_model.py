import pytest
import torch

from chromalux.inference import MODES
from chromalux.model import ChromaLuxGenerator, HVITransform


def test_hvi_round_trip():
    torch.manual_seed(0)
    rgb = torch.rand(2, 3, 32, 32) * 0.9 + 0.05
    hvi = HVITransform()
    assert (hvi.hvi_to_rgb(hvi.rgb_to_hvi(rgb)) - rgb).abs().mean() < 0.01


@pytest.mark.parametrize("mode", MODES)
def test_forward_shape_and_range(mode):
    model = ChromaLuxGenerator(residual_mode=mode).eval()
    x = torch.rand(1, 3, 64, 96)
    with torch.no_grad():
        y = model(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert y.min() >= 0 and y.max() <= 1


def test_parameter_count_matches_report():
    params = sum(p.numel() for p in ChromaLuxGenerator().parameters())
    assert 13.0e6 < params < 14.0e6  # report: 13.48M
