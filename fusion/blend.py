"""Fixed two-band fusion, an equal blend, and validation-calibrated scalar blending."""
import numpy as np


def check_pair(stage, diffusion):
    if (stage.dtype != np.uint8 or diffusion.dtype != np.uint8 or stage.shape != diffusion.shape
            or stage.ndim != 3 or stage.shape[-1] != 3):
        raise ValueError("Expected two aligned HWC uint8 RGB images")


def fixed_blend(stage, diffusion):
    import cv2
    check_pair(stage, diffusion)
    delta = diffusion.astype(np.float64) - stage
    broad = cv2.GaussianBlur(delta, (49, 49), 8, borderType=cv2.BORDER_REFLECT_101)
    return np.rint(np.clip(stage + broad + .5 * (delta - broad), 0, 255)).astype(np.uint8)


def linear_blend(stage, diffusion, alpha=.5):
    check_pair(stage, diffusion)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    return np.rint((1 - alpha) * stage + alpha * diffusion).clip(0, 255).astype(np.uint8)


def calibrate(pairs, cache):
    from collections import defaultdict
    from .images import read_rgb
    groups = defaultdict(list)
    for pair in pairs:
        name = pair['id']
        a = read_rgb(cache / 'stage1' / f'{name}.png').astype(np.float64)
        d = read_rgb(cache / 'diffur3_50' / f'{name}_output.png').astype(np.float64)
        y = read_rgb(pair['gt']).astype(np.float64)
        if a.shape != d.shape or a.shape != y.shape:
            raise ValueError(f"Misaligned calibration images for {name}")
        delta = d - a
        groups[pair['scene']].append([np.mean(delta * (y-a)), np.mean(delta * delta)])
    numerator, denominator = np.mean([np.mean(v, axis=0) for v in groups.values()], axis=0)
    return float(np.clip(numerator / denominator, 0, 1)) if denominator else 0.
