import numpy as np
import pytest
import torch

from chromalux.inference import CHECKPOINT_DIR, auto_gain, enhance, infer_mode, load_generator
from chromalux.model import ChromaLuxGenerator


def test_enhance_handles_non_multiple_of_32():
    model = ChromaLuxGenerator().eval()
    out = enhance(model, torch.rand(1, 3, 50, 70))
    assert out.shape == (1, 3, 50, 70)
    assert out.min() >= 0 and out.max() <= 1


def test_auto_gain_is_clamped():
    dark = np.full((4, 4, 3), 0.01)
    assert np.allclose(auto_gain(dark), 0.01 * 1.75)  # gain capped at 1.75
    bright = np.full((4, 4, 3), 0.99)
    assert auto_gain(bright).max() <= 1.0


def test_infer_mode():
    assert infer_mode("chromalux_direct_rgb_best.pth") == "direct_rgb"
    assert infer_mode("finetuned_best_ssim.pth") == "hvi_dynamic"
    assert infer_mode("my_rgb_run.pth") == "direct_rgb"
    assert infer_mode("other.pth") == "hvi_classic"


def test_load_generator_rejects_wrong_checkpoint(tmp_path):
    path = tmp_path / "bad.pth"
    torch.save({"generator_state_dict": {"not.a.layer": torch.zeros(1)}}, path)
    with pytest.raises(RuntimeError):
        load_generator(path, "direct_rgb", torch.device("cpu"))


@pytest.mark.parametrize("name", ["chromalux_direct_rgb_best.pth", "stable_best_psnr.pth"])
def test_shipped_checkpoints_load(name):
    path = CHECKPOINT_DIR / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    model = load_generator(path, infer_mode(name), torch.device("cpu"))
    assert not model.training
