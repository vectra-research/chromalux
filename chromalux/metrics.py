import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm.auto import tqdm


def image_metrics(prediction, target):
    """PSNR/SSIM for HxWx3 float arrays in [0, 1]."""
    prediction, target = np.clip(prediction, 0, 1), np.clip(target, 0, 1)
    return (
        peak_signal_noise_ratio(target, prediction, data_range=1.0),
        structural_similarity(target, prediction, data_range=1.0, channel_axis=2),
    )


def batch_metrics(prediction, target):
    """Mean PSNR/SSIM over an (N, 3, H, W) batch."""
    pred = prediction.float().detach().cpu().permute(0, 2, 3, 1).numpy()
    tgt = target.float().detach().cpu().permute(0, 2, 3, 1).numpy()
    scores = [image_metrics(p, t) for p, t in zip(pred, tgt)]
    return float(np.mean([s[0] for s in scores])), float(np.mean([s[1] for s in scores]))


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    psnrs, ssims = [], []
    for low, normal, _ in tqdm(loader, desc="Validation", leave=False):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            prediction = model(low.to(device))
        p, s = batch_metrics(prediction, normal)
        psnrs.append(p)
        ssims.append(s)
    return float(np.mean(psnrs)), float(np.mean(ssims))
