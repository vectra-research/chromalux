
# ChromaLux | Deep Learning-Based Low-Light Image Enhancement

**Enhancing visibility. Preserving details. Restoring natural illumination.**

ChromaLux is a deep learning-based image enhancement project that addresses the challenges of capturing images under poor lighting conditions. It aims to recover visual information from dark images by improving illumination, restoring color consistency, and preserving important image details.

The system is built around a **Multi-Scale HVI Network**, incorporating a Modified Residual Dense Block (MRDB) bottleneck and a Direct-RGB residual prediction head. The model is trained and evaluated using the LOL-v2 Real dataset.

---

## Overview

Images captured in low-light environments often suffer from insufficient illumination, reduced contrast, color distortion, and loss of visual details. ChromaLux explores a deep learning approach to address these challenges through multi-scale feature extraction and image reconstruction.

The implementation supports multiple enhancement configurations, allowing different model checkpoints and training strategies to be evaluated.

### Core Architecture

- **Multi-Scale Feature Learning:** Extracts image representations at different spatial scales to capture both global illumination patterns and local image details.
- **HVI Transformation:** Provides an alternative image representation through the HVI-based enhancement pipeline.
- **MRDB Bottleneck:** Uses Modified Residual Dense Blocks for feature extraction and refinement.
- **Direct-RGB Residual Learning:** Uses a residual prediction head to generate enhanced RGB outputs.
- **Adaptive Inference:** Includes image padding and automatic gain adjustment during inference.

## Model Checkpoints and Performance

ChromaLux includes multiple trained checkpoints representing different enhancement modes and optimization stages.

| Model Checkpoint | Architecture Mode | Reported Performance |
|---|---|---|
| `chromalux_direct_rgb_best.pth` | Direct RGB | 20.32 dB PSNR, 0.7769 SSIM |
| `finetuned_best_ssim.pth` | HVI Dynamic | Peak SSIM: 0.7819 |
| `chromalux_native_22db.pth` | HVI Dynamic | Checkpoint available |
| `stable_best_psnr.pth` | HVI Classic | Phase 3 baseline |
| `stable_best_ssim.pth` | HVI Classic | Phase 3 baseline |

**Default inference checkpoint:** `chromalux_direct_rgb_best.pth`

The Direct-RGB checkpoint additionally reports an aligned PSNR of **25.17 dB**.

*Note: Performance values are reported for the LOL-v2 Real full-resolution evaluation. The aligned PSNR is presented separately from the standard PSNR.*

## Repository Architecture

The project follows a modular Python package structure, separating model implementation, dataset handling, optimization, evaluation, and deployment.

```text
ChromaLux/
│
├── chromalux/
│   ├── model.py
│   ├── data.py
│   ├── losses.py
│   ├── metrics.py
│   ├── inference.py
│   ├── train.py
│   ├── finetune.py
│   ├── evaluate.py
│   └── enhance.py
│
├── webapp/
│   ├── app.py
│   ├── templates/
│   └── static/
│
├── checkpoints/
│   └── trained model weights
│
├── data/
│   └── LOL-v2/
│       ├── Real_captured/
│       └── Synthetic/
│
├── notebooks/
│   └── research and experimentation
│
├── tests/
│   └── automated test suite
│
├── requirements.txt
├── run_app.sh
└── README.md
```

### Module Description

| Module | Responsibility |
|---|---|
| `model.py` | Implements ChromaLuxGenerator, HVITransform, and MRDB components. |
| `data.py` | Handles LOL-v2 dataset loading, image pairing, cropping, flipping, and rotation. |
| `losses.py` | Defines Phase3Loss and FinetuneLoss configurations. |
| `metrics.py` | Implements PSNR, SSIM, and validation procedures. |
| `inference.py` | Manages checkpoint loading, image padding, inference, and automatic gain adjustment. |
| `train.py` | Implements the primary Phase 3 training pipeline. |
| `finetune.py` | Supports checkpoint-based fine-tuning. |
| `evaluate.py` | Performs full-resolution model evaluation. |
| `enhance.py` | Provides image enhancement through the command line. |

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Image Processing | OpenCV, NumPy |
| Model Architecture | Multi-Scale HVI Network, MRDB |
| Image Quality Metrics | PSNR, SSIM |
| Web Application | Flask |
| Testing | Pytest |
| Dataset | LOL-v2 Real |

---

## Getting Started

Follow these instructions to configure the project and run the enhancement system locally.

### Prerequisites

- Python 3
- pip package manager
- Git
- Required project dependencies
- LOL-v2 dataset
- Trained model checkpoints for inference

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ChromaLux
```

### 2. Configure the Environment

Create an isolated Python environment:

```bash
python3 -m venv .venv
```

Activate it according to your operating system.

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

Install the packages required by the project:

```bash
pip install -r requirements.txt
```

---

## Running the Application

ChromaLux provides a Flask-based web interface for interacting with the image enhancement system.

### Launch the Web Interface

Execute:

```bash
./run_app.sh
```

Alternatively, start the application using:

```bash
python -m webapp.app
```

Once the server starts, access the interface at:

**http://127.0.0.1:5000**

## Image Enhancement

Individual images can also be enhanced directly through the command-line interface.

```bash
python -m chromalux.enhance photo.jpg --out enhanced/
```

The enhanced output is saved in the specified directory.

## Model Training and Fine-Tuning

The repository provides separate workflows for initial training and checkpoint-based fine-tuning.

### Training from Scratch

Run the Phase 3 training pipeline:

```bash
python -m chromalux.train --out runs/phase3
```

The configured training process uses:

- 100 training epochs
- OneCycleLR learning-rate scheduling
- PSNR-based and SSIM-based checkpoint selection

Expected outputs include:

```text
runs/phase3/
├── best_psnr.pth
├── best_ssim.pth
└── history.csv
```

### Fine-Tuning an Existing Model

To continue training from an existing checkpoint:

```bash
python -m chromalux.finetune \
    --init checkpoints/stable_best_psnr.pth \
    --mode hvi_dynamic \
    --out runs/finetune
```

The fine-tuning configuration uses 30 epochs with cosine learning-rate scheduling.

## Model Evaluation

Full-resolution evaluation can be performed using the evaluation module.

```bash
python -m chromalux.evaluate \
    --checkpoint checkpoints/finetuned_best_ssim.pth \
    --save-dir runs/eval
```

The enhancement mode can be inferred from the checkpoint filename or explicitly configured using `--mode`.

## Testing

The project includes a Pytest-based test suite.

Execute the tests using:

```bash
pytest
```

For additional configuration details, individual modules support the `--help` argument.

---

## Dataset Description

ChromaLux uses the **LOL-v2 (Low-Light) dataset**, with particular emphasis on its Real Captured subset.

The dataset provides paired low-light and normal-light images, enabling supervised learning of the relationship between degraded illumination and corresponding well-exposed images.

### Expected Directory Structure

```text
data/
└── LOL-v2/
    ├── Real_captured/
    └── Synthetic/
```

The default dataset location used by the training and evaluation commands is:

```text
data/LOL-v2/Real_captured
```

A different dataset location can be specified through the `--data-root` argument.

---

## Evaluation Methodology

The enhancement models are evaluated using two commonly used image reconstruction metrics.

### Peak Signal-to-Noise Ratio (PSNR)

PSNR measures the difference between an enhanced image and its corresponding reference image at the pixel level. Higher values generally indicate lower reconstruction error.

### Structural Similarity Index (SSIM)

SSIM evaluates structural similarity by considering luminance, contrast, and structural information. It helps assess how closely the enhanced image preserves the visual structure of the reference.

Both metrics are used to compare model performance and analyze the quality of enhanced outputs.

---

## Implementation Considerations

A few implementation-specific details are important when reproducing the reported results:

1. **Direct-RGB Training:** The original training implementation for the Direct-RGB checkpoint is not available in the research notebooks. The current `train.py` supports `--mode direct_rgb` and reproduces the Phase 3 training recipe, but the loss weights for this configuration have not been validated.

2. **Checkpoint Compatibility:** The current `model.py` contains a GroupNorm layer at the end of the bottleneck that is absent from the shipped checkpoints. When those checkpoints are loaded, this layer retains its default initialization. The observed PSNR impact is below 0.01 dB.

3. **Evaluation Reproducibility:** Matching the reported metrics requires using the corresponding checkpoint, dataset split, inference configuration, and evaluation procedure.

---

## Future Enhancements

Potential directions for extending ChromaLux include:

- Improving illumination recovery in extremely dark environments.
- Preserving fine textures and natural color distributions during enhancement.
- Exploring more effective multi-scale feature extraction strategies.
- Reducing inference latency for faster image processing.
- Improving generalization across different lighting conditions and image domains.
- Investigating deployment on mobile and resource-constrained edge devices.

---

## Acknowledgements

We acknowledge the creators and contributors of the LOL-v2 dataset and the research work that provides the foundation for low-light image enhancement.

---

**ChromaLux — Transforming low-light images into clearer visual experiences through deep learning.**
