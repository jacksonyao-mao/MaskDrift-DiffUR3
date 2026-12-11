"""Shared RGB image and training tensor operations."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random

import numpy as np
import torch

def read_rgb(path: str | Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

def as_tensors(images, device):
    return [torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
            .unsqueeze(0).to(device=device, dtype=torch.float32).div_(255) for image in images]

def crop(images, crop_size, seed, step):
    rng = random.Random(f"{seed}:crop:{step}")
    height, width = images[0].shape[:2]
    size = min(height, width, crop_size)
    y, x = rng.randint(0, height - size), rng.randint(0, width - size)
    flip = rng.choice((1, -1))
    return [image[y:y+size, x:x+size][:, ::flip] for image in images]

def loss_values(pred, target):
    err = pred - target
    rgb = err.abs().mean()
    luminance = (err * err.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(1)
    top, mid, bottom = luminance[:, :-2], luminance[:, 1:-1], luminance[:, 2:]
    dx = top[:, :, 2:] - top[:, :, :-2] + 2*(mid[:, :, 2:] - mid[:, :, :-2]) + bottom[:, :, 2:] - bottom[:, :, :-2]
    dy = bottom[:, :, :-2] - top[:, :, :-2] + 2*(bottom[:, :, 1:-1] - top[:, :, 1:-1]) + bottom[:, :, 2:] - top[:, :, 2:]
    sobel = (dx.abs().mean() + dy.abs().mean()) / 16
    return rgb, sobel

def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)

def atomic_save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)

def quantize(tensor):
    return tensor.clamp(0, 1).mul(255).round().to(torch.uint8)
