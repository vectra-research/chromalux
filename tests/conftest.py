from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def tiny_dataset(tmp_path):
    """Fake LOL-v2 layout: 4 train + 2 test pairs of 80x96 images."""
    rng = np.random.default_rng(0)
    for split, n in [("Train", 4), ("Test", 2)]:
        for kind, prefix, scale in [("Low", "low", 0.2), ("Normal", "normal", 1.0)]:
            folder = tmp_path / split / kind
            folder.mkdir(parents=True)
            for i in range(n):
                pixels = (rng.random((80, 96, 3)) * 255 * scale).astype(np.uint8)
                Image.fromarray(pixels).save(folder / f"{prefix}{i:05d}.png")
    return tmp_path
