import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class HVITransform(nn.Module):
    def __init__(self, density_k=0.2, eps=1e-6):
        super().__init__()
        self.density_k = density_k
        self.eps = eps

    def rgb_to_hvi(self, rgb):
        orig_dtype = rgb.dtype
        rgb = rgb.float()

        r = rgb[:, 0:1]
        g = rgb[:, 1:2]
        b = rgb[:, 2:3]

        value, max_idx = torch.max(rgb, dim=1, keepdim=True)
        min_value = torch.min(rgb, dim=1, keepdim=True)[0]
        delta = value - min_value

        hue = torch.zeros_like(value)
        valid = delta > self.eps

        red_mask = (max_idx == 0) & valid
        green_mask = (max_idx == 1) & valid
        blue_mask = (max_idx == 2) & valid

        hue[red_mask] = (((g - b) / (delta + self.eps)) % 6)[red_mask]
        hue[green_mask] = (((b - r) / (delta + self.eps)) + 2)[green_mask]
        hue[blue_mask] = (((r - g) / (delta + self.eps)) + 4)[blue_mask]

        hue = hue * (torch.pi / 3.0)
        saturation = delta / (value + self.eps)

        collapse = self.density_k * torch.sin(torch.pi * value.clamp(0, 1))

        h_x = collapse * saturation * torch.cos(hue)
        h_y = collapse * saturation * torch.sin(hue)

        out = torch.cat([h_x * 5.0, h_y * 5.0, value], dim=1)
        return out.to(orig_dtype)

    def hvi_to_rgb(self, hvi):
        orig_dtype = hvi.dtype
        hvi = hvi.float()

        h_x = hvi[:, 0:1] / 5.0
        h_y = hvi[:, 1:2] / 5.0
        value = hvi[:, 2:3].clamp(1e-4, 1.0)

        raw_collapse = self.density_k * torch.sin(torch.pi * value.clamp(0, 1))
        collapse = torch.clamp(raw_collapse, min=0.01)

        saturation = (torch.sqrt(h_x ** 2 + h_y ** 2 + self.eps) / collapse).clamp(0.0, 1.0)
        hue = torch.atan2(h_y, h_x)
        hue = torch.where(hue < 0, hue + 2 * torch.pi, hue)

        chroma = value * saturation
        hue_sector = (hue * 3.0 / torch.pi).clamp(0.0, 5.9999)
        intermediate = chroma * (1.0 - torch.abs((hue_sector % 2) - 1.0))
        match = value - chroma

        zeros = torch.zeros_like(chroma)
        red = zeros.clone()
        green = zeros.clone()
        blue = zeros.clone()

        m0 = (hue_sector >= 0) & (hue_sector < 1)
        red[m0], green[m0] = chroma[m0], intermediate[m0]

        m1 = (hue_sector >= 1) & (hue_sector < 2)
        red[m1], green[m1] = intermediate[m1], chroma[m1]

        m2 = (hue_sector >= 2) & (hue_sector < 3)
        green[m2], blue[m2] = chroma[m2], intermediate[m2]

        m3 = (hue_sector >= 3) & (hue_sector < 4)
        green[m3], blue[m3] = intermediate[m3], chroma[m3]

        m4 = (hue_sector >= 4) & (hue_sector < 5)
        red[m4], blue[m4] = intermediate[m4], chroma[m4]

        m5 = (hue_sector >= 5) & (hue_sector <= 6)
        red[m5], blue[m5] = chroma[m5], intermediate[m5]

        rgb = torch.cat([red + match, green + match, blue + match], dim=1)
        rgb = torch.clamp(rgb, min=-0.1, max=1.2)
        return rgb.to(orig_dtype)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ScaleBranch(nn.Module):
    def __init__(self, in_channels, max_channels, downsample_factor):
        super().__init__()
        num_downsamples = int(np.log2(downsample_factor))
        layers = []
        channels = in_channels

        for _ in range(num_downsamples):
            next_channels = min(max_channels, channels * 2)
            layers.extend([
                ConvBlock(channels, next_channels),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ])
            channels = next_channels

        self.branch = nn.Sequential(*layers)
        self.out_channels = channels

    def forward(self, x):
        return self.branch(x)


class MRDB(nn.Module):
    def __init__(self, channels, growth_rate=32, num_dense_layers=4, residual_scale=0.2):
        super().__init__()
        self.residual_scale = residual_scale
        self.dense_layers = nn.ModuleList()

        current_channels = channels
        for _ in range(num_dense_layers):
            self.dense_layers.append(
                nn.Sequential(
                    nn.Conv2d(current_channels, growth_rate, kernel_size=3, padding=1),
                    nn.LeakyReLU(0.2, inplace=True)
                )
            )
            current_channels += growth_rate

        self.fusion = nn.Conv2d(current_channels, channels, kernel_size=1)

    def forward(self, x):
        features = [x]
        for layer in self.dense_layers:
            features.append(layer(torch.cat(features, dim=1)))
        fused = self.fusion(torch.cat(features, dim=1))
        return x + self.residual_scale * fused


class ChromaLuxGenerator(nn.Module):
    def __init__(self, base_channels=48, num_mrdb_blocks=3, residual_mode="direct_rgb"):
        super().__init__()
        self.hvi = HVITransform()
        self.stem = ConvBlock(3, base_channels)
        self.residual_mode = residual_mode

        self.lower_scale = ScaleBranch(base_channels, base_channels * 2, downsample_factor=2)
        self.medium_scale = ScaleBranch(base_channels, base_channels * 4, downsample_factor=8)
        self.higher_scale = ScaleBranch(base_channels, base_channels * 8, downsample_factor=32)

        low_channels = self.lower_scale.out_channels
        medium_channels = self.medium_scale.out_channels
        high_channels = self.higher_scale.out_channels

        self.bottleneck = nn.Sequential(
            *[MRDB(high_channels, growth_rate=32, num_dense_layers=4, residual_scale=0.2) for _ in range(num_mrdb_blocks)],
            nn.GroupNorm(num_groups=8, num_channels=high_channels)
        )

        self.up_high_to_medium = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.Conv2d(high_channels, medium_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.fuse_medium = ConvBlock(medium_channels * 2, medium_channels)

        self.up_medium_to_low = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.Conv2d(medium_channels, low_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.fuse_low = ConvBlock(low_channels * 2, base_channels)
        self.full_resolution_fuse = ConvBlock(base_channels * 2, base_channels)

        self.refinement = nn.Sequential(
            ConvBlock(base_channels, base_channels),
            nn.Conv2d(base_channels, 3, kernel_size=1)
        )

    def forward(self, rgb):
        height, width = rgb.shape[-2:]

        hvi = self.hvi.rgb_to_hvi(rgb)
        stem_features = self.stem(hvi)

        low_features    = self.lower_scale(stem_features)
        medium_features = self.medium_scale(stem_features)
        high_features   = self.higher_scale(stem_features)

        high_features = self.bottleneck(high_features)

        high_up = self.up_high_to_medium(high_features)
        high_up = F.interpolate(high_up, size=medium_features.shape[-2:], mode="nearest")
        medium_fused = self.fuse_medium(torch.cat([medium_features, high_up], dim=1))

        medium_up = self.up_medium_to_low(medium_fused)
        medium_up = F.interpolate(medium_up, size=low_features.shape[-2:], mode="nearest")
        low_fused = self.fuse_low(torch.cat([low_features, medium_up], dim=1))

        full_resolution = F.interpolate(
            low_fused, size=(height, width), mode="bilinear", align_corners=False
        )
        fused_features = self.full_resolution_fuse(
            torch.cat([full_resolution, stem_features], dim=1)
        )

        raw_residual = self.refinement(fused_features)

        if self.residual_mode == "direct_rgb":
            # Direct RGB Residual Mode (Recommended: 20.32 dB / 0.7769 SSIM)
            rgb_residual = torch.tanh(raw_residual)
            rgb_out = (rgb + rgb_residual).clamp(0.0, 1.0)
            return rgb_out
        elif self.residual_mode == "hvi_dynamic":
            # HVI Dynamic Mode (Full V Range)
            xy_res = 0.5 * torch.tanh(raw_residual[:, :2])
            v_res  = 1.0 * torch.tanh(raw_residual[:, 2:3])
            hvi_out_xy = hvi[:, :2] + xy_res
            hvi_out_v  = (hvi[:, 2:3] + v_res).clamp(1e-4, 1.0)
            hvi_out    = torch.cat([hvi_out_xy, hvi_out_v], dim=1)
            return self.hvi.hvi_to_rgb(hvi_out).clamp(0.0, 1.0)
        else:
            # Classical HVI Residual Mode (Phase 3 Baseline)
            hvi_res = 0.5 * torch.tanh(raw_residual)
            hvi_out_xy = hvi[:, :2] + hvi_res[:, :2]
            hvi_out_v  = (hvi[:, 2:3] + hvi_res[:, 2:3]).clamp(1e-4, 1.0)
            hvi_out    = torch.cat([hvi_out_xy, hvi_out_v], dim=1)
            return self.hvi.hvi_to_rgb(hvi_out).clamp(0.0, 1.0)
