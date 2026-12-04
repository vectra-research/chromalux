"""Enhance one or more images from the command line.

    python -m chromalux.enhance photo.jpg other.png --out enhanced/
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF

from chromalux.inference import CHECKPOINT_DIR, MODES, auto_gain, enhance, infer_mode, load_generator
from chromalux.utils import get_device


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("enhanced"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "chromalux_direct_rgb_best.pth")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--no-auto-gain", action="store_true")
    args = parser.parse_args()

    device = get_device()
    model = load_generator(args.checkpoint, args.mode or infer_mode(args.checkpoint.name), device)
    args.out.mkdir(parents=True, exist_ok=True)

    for path in args.images:
        image = TF.to_tensor(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        out = enhance(model, image)[0].permute(1, 2, 0).cpu().numpy()
        if not args.no_auto_gain:
            out = auto_gain(out)
        target = args.out / f"{path.stem}_enhanced.png"
        Image.fromarray((out * 255).astype(np.uint8)).save(target)
        print(f"{path} -> {target}")


if __name__ == "__main__":
    main()
