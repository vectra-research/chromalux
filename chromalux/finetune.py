"""High-PSNR fine-tuning from a trained checkpoint (port of notebooks/chromalux_finetune_22db.ipynb).

    python -m chromalux.finetune --init checkpoints/stable_best_psnr.pth --mode hvi_dynamic --out runs/finetune
"""
import argparse
from pathlib import Path

import torch

from chromalux.data import DEFAULT_DATA_ROOT
from chromalux.inference import CHECKPOINT_DIR, MODES, load_generator
from chromalux.losses import FinetuneLoss
from chromalux.metrics import validate
from chromalux.train import BestCheckpointSaver, make_loaders, train_one_epoch
from chromalux.utils import get_device, seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, default=CHECKPOINT_DIR / "stable_best_psnr.pth")
    parser.add_argument("--mode", choices=MODES, default="hvi_dynamic")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/finetune"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    train_loader, test_loader = make_loaders(args.data_root, args.crop_size, args.batch_size, args.num_workers, device)

    model = load_generator(args.init, args.mode, device)
    base_psnr, base_ssim = validate(model, test_loader, device)
    print(f"baseline from {args.init}: PSNR {base_psnr:.2f} dB | SSIM {base_ssim:.4f}")

    criterion = FinetuneLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    config = {"base_channels": 48, "num_mrdb_blocks": 3, "residual_mode": args.mode, "init": str(args.init)}
    # Only save checkpoints that beat the starting point.
    saver = BestCheckpointSaver(args.out, config, best_psnr=base_psnr, best_ssim=base_ssim)

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, desc=f"ft {epoch}/{args.epochs}")
        scheduler.step()
        psnr, ssim = validate(model, test_loader, device)
        print(f"ft epoch {epoch:02d} | loss {loss:.4f} | PSNR {psnr:.2f} dB | SSIM {ssim:.4f}")
        saver.update(model, epoch, loss, psnr, ssim)

    print(f"done. best PSNR {saver.best_psnr:.2f} dB, best SSIM {saver.best_ssim:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
