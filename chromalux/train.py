"""Phase 3 base training (port of notebooks/chromalux_phase3.ipynb).

    python -m chromalux.train --epochs 100 --out runs/phase3
"""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from chromalux.data import DEFAULT_DATA_ROOT, LOLv2RealDataset, load_split
from chromalux.inference import MODES
from chromalux.metrics import validate
from chromalux.model import ChromaLuxGenerator
from chromalux.utils import get_device, seed_everything


def make_loaders(data_root, crop_size, batch_size, num_workers, device):
    pin = device.type == "cuda"
    train_ds = LOLv2RealDataset(*load_split(data_root, "Train"), crop_size=crop_size, train=True)
    test_ds = LOLv2RealDataset(*load_split(data_root, "Test"), crop_size=crop_size, train=False)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin, drop_last=True),
        DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=pin),
    )


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, step_scheduler=None, desc="train"):
    """One epoch with AMP, FP32 losses, non-finite skipping and grad clipping. Returns mean loss."""
    model.train()
    total, steps = 0.0, 0
    bar = tqdm(loader, desc=desc, leave=False)
    for low, normal, _ in bar:
        low, normal = low.to(device, non_blocking=True), normal.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            prediction = model(low)
        loss = criterion(prediction.float(), normal.float())
        if not torch.isfinite(loss):
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        if not torch.isfinite(grad_norm):
            scaler.update()
            continue
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # Only advance a per-step scheduler when the optimizer actually stepped (scale didn't drop).
        if step_scheduler is not None and scaler.get_scale() >= scale_before:
            step_scheduler.step()

        total += loss.item()
        steps += 1
        bar.set_postfix(loss=f"{total / steps:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")
    return total / max(1, steps)


class BestCheckpointSaver:
    """Writes best_psnr.pth / best_ssim.pth and a history.csv into out_dir."""

    def __init__(self, out_dir, config, best_psnr=-float("inf"), best_ssim=-float("inf")):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.best_psnr, self.best_ssim = best_psnr, best_ssim
        self.history = self.out_dir / "history.csv"

    def update(self, model, epoch, loss, psnr, ssim):
        new_file = not self.history.exists()
        with open(self.history, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["epoch", "loss", "psnr", "ssim"])
            writer.writerow([epoch, f"{loss:.6f}", f"{psnr:.4f}", f"{ssim:.6f}"])

        checkpoint = {"epoch": epoch, "generator_state_dict": model.state_dict(), "psnr": psnr, "ssim": ssim, "config": self.config}
        if psnr > self.best_psnr:
            self.best_psnr = psnr
            torch.save(checkpoint, self.out_dir / "best_psnr.pth")
            print(f"  saved best PSNR {psnr:.2f} dB")
        if ssim > self.best_ssim:
            self.best_ssim = ssim
            torch.save(checkpoint, self.out_dir / "best_ssim.pth")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/phase3"))
    parser.add_argument("--mode", choices=MODES, default="hvi_classic")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--max-lr", type=float, default=2e-4)
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from chromalux.losses import Phase3Loss

    seed_everything(args.seed)
    device = get_device()
    train_loader, test_loader = make_loaders(args.data_root, args.crop_size, args.batch_size, args.num_workers, device)
    print(f"device={device} train_pairs={len(train_loader.dataset)} test_pairs={len(test_loader.dataset)}")

    model = ChromaLuxGenerator(base_channels=48, num_mrdb_blocks=3, residual_mode=args.mode).to(device)
    criterion = Phase3Loss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.max_lr, total_steps=args.epochs * len(train_loader),
        pct_start=0.15, anneal_strategy="cos", div_factor=10.0, final_div_factor=100.0,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    config = {"base_channels": 48, "num_mrdb_blocks": 3, "residual_mode": args.mode, "crop_size": args.crop_size, "seed": args.seed}
    saver = BestCheckpointSaver(args.out, config)

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, scheduler, desc=f"epoch {epoch}/{args.epochs}")
        if epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs:
            psnr, ssim = validate(model, test_loader, device)
            print(f"epoch {epoch:03d} | loss {loss:.4f} | PSNR {psnr:.2f} dB | SSIM {ssim:.4f}")
            saver.update(model, epoch, loss, psnr, ssim)
        else:
            print(f"epoch {epoch:03d} | loss {loss:.4f}")

    print(f"done. best PSNR {saver.best_psnr:.2f} dB, best SSIM {saver.best_ssim:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
