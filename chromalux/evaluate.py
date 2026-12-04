"""Full-resolution LOL-v2 benchmark: raw and exposure-aligned PSNR, SSIM.

    python -m chromalux.evaluate --checkpoint checkpoints/chromalux_direct_rgb_best.pth
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

from chromalux.data import DEFAULT_DATA_ROOT, load_split
from chromalux.inference import CHECKPOINT_DIR, MODES, enhance, infer_mode, load_generator
from chromalux.metrics import image_metrics
from chromalux.utils import get_device


def evaluate(model, low_files, high_files, device, save_dir=None):
    rows = []
    for low_path, high_path in tqdm(list(zip(low_files, high_files)), desc="benchmark"):
        low = TF.to_tensor(Image.open(low_path).convert("RGB")).unsqueeze(0).to(device)
        target = np.asarray(Image.open(high_path).convert("RGB"), dtype=np.float32) / 255.0
        out = enhance(model, low)[0].permute(1, 2, 0).cpu().numpy()

        psnr, ssim = image_metrics(out, target)
        # Global luminance alignment to GT, as in the notebook's "aligned" numbers.
        aligned = np.clip(out * (target.mean() + 1e-6) / (out.mean() + 1e-6), 0, 1)
        aligned_psnr, _ = image_metrics(aligned, target)
        rows.append((low_path.name, psnr, ssim, aligned_psnr))

        if save_dir:
            Image.fromarray((out * 255).astype(np.uint8)).save(Path(save_dir) / low_path.name)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "chromalux_direct_rgb_best.pth")
    parser.add_argument("--mode", choices=MODES, help="defaults to the mode known for the checkpoint filename")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--save-dir", type=Path, help="write enhanced images here")
    args = parser.parse_args()

    device = get_device()
    mode = args.mode or infer_mode(args.checkpoint.name)
    model = load_generator(args.checkpoint, mode, device)
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    rows = evaluate(model, *load_split(args.data_root, "Test"), device, args.save_dir)
    psnr, ssim, aligned = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
    print(f"\n{args.checkpoint.name} [{mode}] on {len(rows)} test images")
    print(f"  PSNR    mean {psnr.mean():.2f} dB | median {np.median(psnr):.2f} dB | min {psnr.min():.2f} | max {psnr.max():.2f}")
    print(f"  SSIM    mean {ssim.mean():.4f}")
    print(f"  Aligned PSNR mean {aligned.mean():.2f} dB | median {np.median(aligned):.2f} dB")
    worst = sorted(rows, key=lambda r: r[1])[:5]
    print("  lowest PSNR: " + ", ".join(f"{r[0]} ({r[1]:.2f})" for r in worst))


if __name__ == "__main__":
    main()
