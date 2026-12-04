"""Checkpoint loading and full-resolution inference, shared by the web app and CLIs."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from chromalux.model import ChromaLuxGenerator

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
MODES = ("direct_rgb", "hvi_dynamic", "hvi_classic")

# Output head each shipped checkpoint was trained with.
CHECKPOINT_MODES = {
    "chromalux_direct_rgb_best.pth": "direct_rgb",
    "chromalux_native_22db.pth": "hvi_dynamic",
    "finetuned_best_ssim.pth": "hvi_dynamic",
    "stable_best_psnr.pth": "hvi_classic",
    "stable_best_ssim.pth": "hvi_classic",
}


def infer_mode(filename):
    return CHECKPOINT_MODES.get(filename, "direct_rgb" if "rgb" in filename else "hvi_classic")


def load_generator(path, residual_mode, device):
    model = ChromaLuxGenerator(base_channels=48, num_mrdb_blocks=3, residual_mode=residual_mode)
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("generator_state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Shipped checkpoints predate the bottleneck GroupNorm (bottleneck.3); default init changes PSNR <0.01 dB.
    missing = [k for k in missing if not k.startswith("bottleneck.3.")]
    if missing or unexpected:
        raise RuntimeError(f"{path}: checkpoint does not match model (missing={missing[:5]}, unexpected={unexpected[:5]})")
    return model.to(device).eval()


@torch.no_grad()
def enhance(model, image):
    """image: (1, 3, H, W) in [0, 1]. Pads to a multiple of 32 (deepest branch downsamples 32x)."""
    h, w = image.shape[-2:]
    padded = F.pad(image, [0, (32 - w % 32) % 32, 0, (32 - h % 32) % 32], mode="reflect")
    with torch.autocast(device_type=image.device.type, enabled=image.device.type == "cuda"):
        out = model(padded)
    return out[:, :, :h, :w].float().clamp(0.0, 1.0)


def auto_gain(image, brightness_gain=1.0, target_p95=0.88, gain_range=(0.8, 1.75)):
    """ISP-style exposure correction on an HxWx3 array: scale so the 95th percentile hits target_p95."""
    gain = float(np.clip(target_p95 / max(np.percentile(image, 95), 1e-4), *gain_range))
    return np.clip(image * gain * brightness_gain, 0.0, 1.0)
