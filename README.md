# ChromaLux – Low-Light Image Enhancement Using Deep Learning

**ChromaLux** is a deep learning-based low-light image enhancement system designed to transform poorly illuminated images into brighter, clearer, and visually enhanced images while preserving natural colors and fine details.

The project uses a **Multi-Scale HVI Network** featuring an MRDB bottleneck and a Direct-RGB residual head. It is trained and evaluated using the LOL-v2 Real dataset.

## Model Performance

The following checkpoints represent different training stages and enhancement configurations.

| Checkpoint | Enhancement Mode | LOL-v2 Real Test Performance |
|---|---|---|
| `chromalux_direct_rgb_best.pth` | `direct_rgb` | 20.32 dB PSNR, 0.7769 SSIM, 25.17 dB aligned PSNR |
| `finetuned_best_ssim.pth` | `hvi_dynamic` | 0.7819 peak SSIM |
| `chromalux_native_22db.pth` | `hvi_dynamic` | — |
| `stable_best_psnr.pth` | `hvi_classic` | Phase 3 baseline |
| `stable_best_ssim.pth` | `hvi_classic` | Phase 3 baseline |

**Default checkpoint:** `chromalux_direct_rgb_best.pth`

## Key Features

- **Multi-Scale HVI Network:** Captures image features at multiple spatial scales for effective enhancement.
- **MRDB Bottleneck:** Uses Modified Residual Dense Blocks to extract and refine image features.
- **Direct-RGB Residual Head:** Predicts enhanced RGB images through a residual learning approach.
- **Multiple Enhancement Modes:** Supports `direct_rgb`, `hvi_dynamic`, and `hvi_classic` configurations.
- **Image Quality Evaluation:** Uses PSNR and SSIM metrics to assess enhancement performance.
- **Web-Based Interface:** Provides a Flask-powered interface for enhancing images.
- **Image Preprocessing:** Includes padding-to-32 inference and automatic gain adjustment.

## Project Structure

```text
ChromaLux/
│
├── chromalux/
│   ├── model.py          # Generator, HVITransform, MRDB
│   ├── data.py           # LOL-v2 dataset and preprocessing
│   ├── losses.py         # Training and fine-tuning loss functions
│   ├── metrics.py        # PSNR, SSIM and validation
│   ├── inference.py      # Checkpoint loading and inference
│   ├── train.py          # Base model training
│   ├── finetune.py       # High-PSNR fine-tuning
│   ├── evaluate.py       # Full-resolution evaluation
│   └── enhance.py        # Image enhancement pipeline
│
├── webapp/
│   ├── app.py            # Flask application
│   ├── templates/        # HTML templates
│   └── static/           # CSS, JavaScript and assets
│
├── tests/                # Pytest test suite
├── checkpoints/          # Trained model weights
├── data/
│   └── LOL-v2/
│       ├── Real_captured/
│       └── Synthetic/
│
├── notebooks/            # Research and experimentation notebooks
├── requirements.txt
├── run_app.sh
└── README.md
```

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **Image Processing:** OpenCV, NumPy
- **Evaluation Metrics:** PSNR, SSIM
- **Web Framework:** Flask
- **Dataset:** LOL-v2 Real

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ChromaLux
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate the environment:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

Run all commands from the project root directory.

### 1. Launch the Web Application

Start the Flask-based interface:

```bash
./run_app.sh
```

Alternatively:

```bash
python -m webapp.app
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

### 2. Enhance an Image

```bash
python -m chromalux.enhance photo.jpg --out enhanced/
```

### 3. Evaluate a Model

Evaluate a trained checkpoint on the full-resolution dataset:

```bash
python -m chromalux.evaluate \
    --checkpoint checkpoints/finetuned_best_ssim.pth \
    --save-dir runs/eval
```

The enhancement mode is inferred from the checkpoint filename by default. It can also be specified using `--mode`.

### 4. Train the Model

Train the model from scratch using the Phase 3 training configuration:

```bash
python -m chromalux.train --out runs/phase3
```

The training process uses 100 epochs and OneCycleLR scheduling. It generates:

- `best_psnr.pth`
- `best_ssim.pth`
- `history.csv`

### 5. Fine-Tune an Existing Checkpoint

```bash
python -m chromalux.finetune \
    --init checkpoints/stable_best_psnr.pth \
    --mode hvi_dynamic \
    --out runs/finetune
```

The fine-tuning configuration uses 30 epochs with cosine learning-rate scheduling.

### 6. Run Tests

```bash
pytest
```

## Dataset

ChromaLux uses the **LOL-v2 (Low-Light) dataset**, particularly the Real Captured subset, for training and evaluation.

The dataset contains paired low-light and normal-light images, allowing the model to learn the mapping between degraded illumination and enhanced image quality.

Expected dataset location:

```text
data/LOL-v2/
├── Real_captured/
└── Synthetic/
```

The default `--data-root` points to:

```text
data/LOL-v2/Real_captured
```

## Evaluation Metrics

| Metric | Description |
|---|---|
| PSNR | Measures pixel-level reconstruction quality. |
| SSIM | Measures structural similarity between enhanced and reference images. |

Higher PSNR and SSIM values generally indicate better image reconstruction quality.

## Implementation Notes

- The training implementation for the Direct-RGB checkpoint is not available in the original notebooks.
- `train.py` reproduces the Phase 3 training recipe and supports `--mode direct_rgb`, but the loss weights for this configuration have not been validated.
- `model.py` contains a GroupNorm layer at the end of the bottleneck that is absent from the shipped checkpoints. When loading those checkpoints, the layer retains its default initialization. The observed PSNR impact is below 0.01 dB.
- Each command supports the `--help` option for additional configuration details.

## Future Scope

Potential directions for further development include:

- Improving enhancement quality while preserving natural image colors.
- Exploring more effective multi-scale feature extraction techniques.
- Optimizing inference speed for real-time image enhancement.
- Improving generalization across different low-light environments.
- Extending deployment to mobile and edge devices.

## Acknowledgements

We acknowledge the LOL-v2 dataset and the research contributions that inspired the development of ChromaLux.

---

**ChromaLux – Bringing clarity to low-light images through deep learning.**
