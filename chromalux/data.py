"""LOL-v2 paired dataset (low-light / normal-light)."""
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "LOL-v2" / "Real_captured"


def list_images(folder):
    return sorted(
        (p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: p.name.lower(),
    )


def pair_images(low_dir, normal_dir):
    """Pair images by sorted position (lowNNNNN.png <-> normalNNNNN.png)."""
    low_files, normal_files = list_images(low_dir), list_images(normal_dir)
    if len(low_files) != len(normal_files):
        raise ValueError(f"Mismatch: {len(low_files)} low vs {len(normal_files)} normal images in {low_dir}")
    return low_files, normal_files


def load_split(root, split):
    """split is 'Train' or 'Test'."""
    root = Path(root)
    return pair_images(root / split / "Low", root / split / "Normal")


def _pad_to(low, high, size):
    width, height = low.size
    if width < size or height < size:
        pad = [0, 0, max(0, size - width), max(0, size - height)]
        low = TF.pad(low, pad, padding_mode="reflect")
        high = TF.pad(high, pad, padding_mode="reflect")
    return low, high


class LOLv2RealDataset(Dataset):
    """Train: random crop + flips + 90-degree rotations. Val: deterministic center crop."""

    def __init__(self, low_files, high_files, crop_size=256, train=True):
        if len(low_files) != len(high_files):
            raise ValueError("Image count mismatch.")
        self.low_files = low_files
        self.high_files = high_files
        self.crop_size = crop_size
        self.train = train

    def __len__(self):
        return len(self.low_files)

    def __getitem__(self, index):
        low = Image.open(self.low_files[index]).convert("RGB")
        high = Image.open(self.high_files[index]).convert("RGB")
        low, high = _pad_to(low, high, self.crop_size)
        width, height = low.size
        size = self.crop_size

        if self.train:
            top, left = random.randint(0, height - size), random.randint(0, width - size)
        else:
            top, left = (height - size) // 2, (width - size) // 2
        low, high = TF.crop(low, top, left, size, size), TF.crop(high, top, left, size, size)

        if self.train:
            if random.random() < 0.5:
                low, high = TF.hflip(low), TF.hflip(high)
            if random.random() < 0.5:
                low, high = TF.vflip(low), TF.vflip(high)
            angle = random.choice([0, 90, 180, 270])
            if angle:
                low, high = TF.rotate(low, angle), TF.rotate(high, angle)

        return TF.to_tensor(low), TF.to_tensor(high), self.low_files[index].name
