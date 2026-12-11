"""Frozen VGG features and the matched auxiliary objectives used by the students."""
import math

import torch
from torch import nn
from torch.nn import functional as F

class FrozenVGGFeatures(nn.Module):
    """ImageNet VGG16 through relu2_2; parameters frozen, input gradients retained."""
    def __init__(self, untrained=False):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        # Feature construction must not alter generator/crop initialization streams.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            weights = None if untrained else VGG16_Weights.IMAGENET1K_V1
            self.features = vgg16(weights=weights).features[:9]
        self.features.requires_grad_(False)
        self.features.eval()
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))
        self.untrained = untrained

    def forward(self, image):
        return self.features((image - self.mean) / self.std)

def paired_feature_samples(generated, target, count=256, generator=None):
    """Sample identical spatial coordinates for each generated/target image pair."""
    if generated.shape != target.shape or generated.ndim != 4 or count < 1:
        raise ValueError("Expected equal [B,C,H,W] features and a positive sample count")
    positions = generated.shape[-2] * generated.shape[-1]
    count = min(count, positions)
    indices = torch.stack([torch.randperm(positions, generator=generator)[:count]
                           for _ in range(generated.shape[0])]).to(generated.device)
    indices = indices.unsqueeze(-1).expand(-1, -1, generated.shape[1])
    return (generated.flatten(2).transpose(1, 2).gather(1, indices),
            target.detach().flatten(2).transpose(1, 2).gather(1, indices))

def feature_matching_loss(generated, target):
    # Use the target's fixed RMS scale to make the feature loss less unit-dependent.
    scale = target.detach().square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-3)
    return ((generated - target.detach()) / scale).square().mean()

def spatial_drifting_loss(generated, target, radii=(0.02, 0.05, 0.2)):
    """Return a scalar detached-target drift regression loss for [B,N,C] tokens.

    Each image supplies its own positive clean tokens and negative generated
    tokens. Distances and force normalization are computed per image in float32.
    Generated self-neighbors are excluded. Finite empirical fields can be nonzero
    even for equal positive/negative sets due to that leave-one-out convention.
    """
    if generated.shape != target.shape or generated.ndim != 3:
        raise ValueError("Expected equal [B,N,C] generated and target tensors")
    if not radii or any(radius <= 0 for radius in radii):
        raise ValueError("radii must contain positive values")
    if generated.shape[1] < 2:
        raise ValueError("Drifting requires at least two sampled spatial positions")
    generated_float = generated.float()
    with torch.no_grad():
        current = generated_float.detach()
        clean = target.detach().float()
        pool = torch.cat((current, clean), dim=1)
        # Translation leaves distances unchanged and avoids cancellation for nearly
        # constant feature maps. Direct distances avoid squared-norm subtraction.
        feature_center = pool.mean(1, keepdim=True)
        current, pool = current - feature_center, pool - feature_center
        distances = torch.cdist(current, pool, compute_mode="donot_use_mm_for_euclid_dist")
        distance_scale = distances.mean((1, 2), keepdim=True).clamp_min(1e-3)
        feature_scale = (distance_scale / math.sqrt(current.shape[-1])).clamp_min(1e-3)
        normalized_pool = pool / feature_scale
        num_positions = current.shape[1]
        self_mask = F.pad(torch.eye(num_positions, device=current.device, dtype=torch.bool),
                          (0, num_positions)).unsqueeze(0)
        force = torch.zeros_like(current)
        for radius in radii:
            scores = (-distances / distance_scale / radius).masked_fill(self_mask, -torch.inf)
            # The geometric mean of row/column affinities, evaluated in log space.
            log_affinity = (F.log_softmax(scores, -1) + F.log_softmax(scores, -2)) * 0.5
            affinity = log_affinity.exp()
            negative, positive = affinity.split(num_positions, dim=-1)
            attraction = torch.bmm(positive, normalized_pool[:, num_positions:]) * negative.sum(-1, keepdim=True)
            repulsion = torch.bmm(negative, normalized_pool[:, :num_positions]) * positive.sum(-1, keepdim=True)
            velocity = attraction - repulsion
            rms = velocity.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-4)
            force += velocity / rms
        # Average the radii so changing their count does not rescale the objective.
        regression_target = current / feature_scale + force / len(radii)
    return F.mse_loss((generated_float - feature_center) / feature_scale, regression_target)
