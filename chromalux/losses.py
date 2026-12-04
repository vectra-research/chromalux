"""Training objectives. Inputs are expected in FP32: VGG activations overflow FP16 (>65504)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GTMeanLoss(nn.Module):
    def forward(self, prediction, target):
        return F.l1_loss(prediction.mean(dim=(2, 3)), target.mean(dim=(2, 3)))


class ColorConsistencyLoss(nn.Module):
    def forward(self, prediction, target):
        pred_norm = F.normalize(prediction, dim=1, eps=1e-6)
        tgt_norm = F.normalize(target, dim=1, eps=1e-6)
        cosine_sim = (pred_norm * tgt_norm).sum(dim=1).clamp(-1.0, 1.0)
        return (1.0 - cosine_sim).mean()


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps2 = eps ** 2

    def forward(self, prediction, target):
        return torch.mean(torch.sqrt((prediction - target) ** 2 + self.eps2))


class VGGPerceptualLoss(nn.Module):
    def __init__(self, feature_layer=9):  # relu2_2
        super().__init__()
        import torchvision.models as models

        vgg19 = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.features = nn.Sequential(*list(vgg19.children())[:feature_layer]).eval()
        for p in self.features.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, prediction, target):
        pred_feat = self.features((prediction - self.mean) / self.std)
        with torch.no_grad():
            tgt_feat = self.features((target - self.mean) / self.std)
        return F.l1_loss(pred_feat, tgt_feat)


class Phase3Loss(nn.Module):
    """100-epoch base objective: L1 + GT-mean + color + VGG (chromalux_phase3.ipynb)."""

    def __init__(self, l1=1.0, gt_mean=0.5, color=0.05, vgg=0.005):
        super().__init__()
        self.w = dict(l1=l1, gt_mean=gt_mean, color=color, vgg=vgg)
        self.gt_mean, self.color, self.vgg = GTMeanLoss(), ColorConsistencyLoss(), VGGPerceptualLoss()

    def forward(self, prediction, target):
        return (
            self.w["l1"] * F.l1_loss(prediction, target)
            + self.w["gt_mean"] * self.gt_mean(prediction, target)
            + self.w["color"] * self.color(prediction, target)
            + self.w["vgg"] * self.vgg(prediction, target)
        )


class FinetuneLoss(nn.Module):
    """High-PSNR fine-tune objective: Charbonnier + SSIM + color (chromalux_finetune_22db.ipynb)."""

    def __init__(self, charbonnier=1.0, ssim=0.2, color=0.02):
        super().__init__()
        from pytorch_msssim import ssim as ssim_fn

        self.ssim_fn = ssim_fn
        self.w = dict(charbonnier=charbonnier, ssim=ssim, color=color)
        self.charbonnier, self.color = CharbonnierLoss(), ColorConsistencyLoss()

    def forward(self, prediction, target):
        ssim_loss = 1.0 - self.ssim_fn(prediction, target, data_range=1.0, size_average=True)
        return (
            self.w["charbonnier"] * self.charbonnier(prediction, target)
            + self.w["ssim"] * ssim_loss
            + self.w["color"] * self.color(prediction, target)
        )
