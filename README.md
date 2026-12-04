# ChromaLux

Low-light image enhancement with a multi-scale HVI network (MRDB bottleneck, Direct-RGB residual head), trained on LOL-v2 Real.

| Checkpoint | Mode | LOL-v2 Real test (full-res) |
|---|---|---|
| `chromalux_direct_rgb_best.pth` (default) | `direct_rgb` | 20.32 dB PSNR, 0.7769 SSIM, 25.17 dB aligned |
| `finetuned_best_ssim.pth` | `hvi_dynamic` | 0.7819 SSIM peak |
| `chromalux_native_22db.pth` | `hvi_dynamic` | |
| `stable_best_psnr.pth` / `stable_best_ssim.pth` | `hvi_classic` | 100-epoch Phase 3 baseline |

## Layout

```
chromalux/            Python package
  model.py            ChromaLuxGenerator, HVITransform, MRDB
  data.py             LOL-v2 pairing + dataset (crops, flips, rotations)
  losses.py           Phase3Loss (L1+mean+color+VGG), FinetuneLoss (Charbonnier+SSIM+color)
  metrics.py          PSNR / SSIM, validation loop
  inference.py        checkpoint loading, pad-to-32 inference, auto-gain
  train.py            base training         (python -m chromalux.train)
  finetune.py         high-PSNR fine-tuning (python -m chromalux.finetune)
  evaluate.py         full-res benchmark    (python -m chromalux.evaluate)
  enhance.py          enhance image files   (python -m chromalux.enhance)
webapp/               Flask UI (app.py, templates/, static/)
tests/                pytest suite
checkpoints/          trained .pth weights
data/LOL-v2/          dataset (Real_captured/, Synthetic/)
notebooks/            original research notebooks (archive/ = superseded copies)
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run everything from the project root.

```bash
# Web UI on http://127.0.0.1:5000
./run_app.sh                       # or: python -m webapp.app

# Enhance images
python -m chromalux.enhance photo.jpg --out enhanced/

# Benchmark a checkpoint (mode is inferred from the filename; override with --mode)
python -m chromalux.evaluate --checkpoint checkpoints/finetuned_best_ssim.pth --save-dir runs/eval

# Train from scratch (100 epochs, OneCycleLR); writes best_psnr.pth, best_ssim.pth, history.csv
python -m chromalux.train --out runs/phase3

# Fine-tune an existing checkpoint (30 epochs, cosine LR)
python -m chromalux.finetune --init checkpoints/stable_best_psnr.pth --mode hvi_dynamic --out runs/finetune

# Tests
pytest
```

`--data-root` defaults to `data/LOL-v2/Real_captured`. Each command has `--help`.

## Notes

- The Direct-RGB checkpoint's training code isn't in any notebook. `train.py` reproduces the Phase 3 recipe and accepts `--mode direct_rgb`, but its loss weights for that head are untested.
- `model.py` has a GroupNorm at the end of the bottleneck that none of the shipped checkpoints contain. Loading leaves it at its default init, which changes PSNR by under 0.01 dB.
