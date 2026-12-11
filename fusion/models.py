"""Learnable fusion maps and the one-pass residual student."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

FUSION_VARIANTS = ('tied', 'two_map', 'tied_residual', 'two_map_residual', 'diffusion_residual')
STUDENT_VARIANTS = tuple(f'{target}_{loss}' for target in ('clean', 'teacher')
                         for loss in ('supervised', 'feature', 'drift'))
VARIANTS = FUSION_VARIANTS + STUDENT_VARIANTS


class ConvBlock(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(nn.Conv2d(inputs, outputs, 3, padding=1), nn.LeakyReLU(0.1),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.LeakyReLU(0.1))

class ResidualStudent(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256)):
        super().__init__()
        if len(widths) < 2 or any(w < 1 for w in widths):
            raise ValueError("At least two positive widths required")
        self.encoders = nn.ModuleList()
        channels = 6
        for width in widths:
            self.encoders.append(ConvBlock(channels, width))
            channels = width
        self.decoders = nn.ModuleList(ConvBlock(widths[i + 1] + widths[i], widths[i])
                                     for i in range(len(widths) - 2, -1, -1))
        # Four outputs preserve the archived parameterization; slide 9 uses only RGB.
        self.output = nn.Conv2d(widths[0], 4, 1)
        # A small nonzero RGB projection allows gradients into the trunk at step 1.
        nn.init.normal_(self.output.weight, mean=0, std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, a):
        if x.ndim != 4 or x.shape != a.shape or x.shape[1] != 3:
            raise ValueError("Expected equal [B,3,H,W] wet and Stage-I images")
        height, width = x.shape[-2:]
        multiple = 2 ** (len(self.encoders) - 1)
        features = []
        image = F.pad(torch.cat((x, a), 1), (0, (-width) % multiple, 0, (-height) % multiple), mode="replicate")
        for i, layer in enumerate(self.encoders):
            image = layer(F.avg_pool2d(image, 2) if i else image)
            features.append(image)
        for layer, skip in zip(self.decoders, reversed(features[:-1])):
            image = F.interpolate(image, skip.shape[-2:], mode="bilinear", align_corners=False)
            image = layer(torch.cat((image, skip), 1))
        logits = self.output(image)[..., :height, :width]
        return a + logits[:, :3]

class LearnedFusion(nn.Module):
    """The same 9-channel U-Net and 5-channel projection in every fusion ablation."""
    def __init__(self, variant, width):
        super().__init__()
        self.variant = variant
        widths = [width * n for n in (1, 2, 4, 8)]
        self.down = nn.ModuleList(ConvBlock(a, b) for a, b in zip([9] + widths, widths))
        self.up = nn.ModuleList(ConvBlock(widths[i] + widths[i - 1], widths[i - 1])
                                for i in (3, 2, 1))
        self.head = nn.Conv2d(width, 5, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, wet, stage, diffusion, broad):
        x = torch.cat((wet, stage, diffusion), 1) * 2 - 1
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % 8, 0, -h % 8), mode='replicate')
        skips = []
        for i, block in enumerate(self.down):
            x = block(F.avg_pool2d(x, 2) if i else x)
            skips.append(x)
        for block, skip in zip(self.up, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = block(torch.cat((x, skip), 1))
        logits = self.head(x)[..., :h, :w]
        if self.variant == 'diffusion_residual':
            return diffusion + 0.1 * logits[:, 2:].tanh()
        weights = logits[:, :2]
        if self.variant in ('tied', 'tied_residual'):
            weights = weights.mean(1, keepdim=True).expand_as(weights)
        low, high = weights.sigmoid().chunk(2, dim=1)
        blended = stage + low * broad + high * (diffusion - stage - broad)
        if self.variant in ('tied_residual', 'two_map_residual'):
            blended = blended + 0.1 * logits[:, 2:].tanh()
        return blended

def build(variant, width):
    if variant in FUSION_VARIANTS:
        return LearnedFusion(variant, width)
    if variant in STUDENT_VARIANTS:
        return ResidualStudent(widths=tuple(width * n for n in (1, 2, 4, 8)))
    raise ValueError(f'Unknown study variant {variant!r}')
