"""Reliability estimates and reference-based metrics for the mask experiment."""

from collections.abc import Mapping
import math

import cv2
import numpy as np


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32, copy=False), cv2.COLOR_RGB2GRAY)


def _sobel(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return signed derivatives in the x and y directions."""
    return (
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8),
    )


def _sobel_disagreement(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first_dx, first_dy = _sobel(_luminance(first))
    second_dx, second_dy = _sobel(_luminance(second))
    return (np.abs(first_dx - second_dx) + np.abs(first_dy - second_dy)) / 2


def discrepancy_signals(x: np.ndarray, a: np.ndarray) -> dict[str, np.ndarray]:
    """Per-pixel wet/Stage I disagreement for two aligned RGB images."""
    return {
        "color": np.abs(x - a).mean(axis=2),
        "gradient": _sobel_disagreement(x, a),
    }


def filtering_signals(x: np.ndarray) -> dict[str, np.ndarray]:
    """Local structure and high-frequency responses of the wet input."""
    gray = _luminance(x)
    dx, dy = _sobel(gray)
    mean = cv2.blur(gray, (5, 5))
    variance = np.maximum(cv2.blur(gray**2, (5, 5)) - mean**2, 0)
    fine = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
    coarse = cv2.GaussianBlur(gray, (0, 0), sigmaX=3.0)
    return {
        "edge": (np.abs(dx) + np.abs(dy)) / 2,
        "variance": variance,
        "residual": (np.abs(gray - fine) + np.abs(gray - coarse)) / 2,
    }


def estimate_mask(
    x: np.ndarray,
    a: np.ndarray,
    method: str,
    scales: Mapping[str, float],
    sigma: float = 2.0,
) -> np.ndarray:
    """Estimate wet-input reliability from RGB floats in [0, 1].

    Each scale is the training-only 95th percentile for its named signal.
    """
    if method == "cross":
        signals = discrepancy_signals(x, a)
    elif method == "filter":
        signals = filtering_signals(x)
    else:
        raise ValueError(f"Unknown mask estimation method: {method}")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Mask smoothing sigma must be finite and nonnegative")

    normalized = []
    for name, signal in signals.items():
        scale = float(scales[name])
        if not math.isfinite(scale) or scale < 0:
            raise ValueError(f"Scale for {name} must be finite and nonnegative")
        minimum_scale = np.finfo(np.float32).eps
        normalized.append(np.clip(signal / max(scale, minimum_scale), 0, 1))
    degradation = np.mean(normalized, axis=0, dtype=np.float32)
    if sigma > 0:
        degradation = cv2.GaussianBlur(degradation, (0, 0), sigmaX=sigma)
    return np.clip(1 - degradation, 0, 1)


def region_metrics(
    pred: np.ndarray, x: np.ndarray, gt: np.ndarray
) -> dict[str, float | None]:
    """Score aligned RGB floats in [0, 1] with fixed X/GT evaluation proxies.

    A Gaussian blur with sigma 2 pixels smooths the mean absolute RGB
    difference between wet input and clean reference. A pixel with smoothed
    difference <= 0.03 is in the reliable proxy; one above 0.1 is in the
    corrupted proxy. All methods use the same regions for a given input.
    """
    rgb_error = pred - gt
    rgb_absolute_error = np.abs(rgb_error)
    gradient_error = _sobel_disagreement(pred, gt)
    wet_reference_error = np.abs(x - gt).mean(axis=2)
    proxy_error = cv2.GaussianBlur(wet_reference_error, (0, 0), sigmaX=2.0)
    reliable = proxy_error <= 0.03
    corrupted = proxy_error > 0.1
    metrics = {
        "rgb_mae": float(rgb_absolute_error.mean()),
        "sobel_mae": float(gradient_error.mean()),
        "reliable_coverage": float(reliable.mean()),
        "corrupted_coverage": float(corrupted.mean()),
        "reliable_gt_mae": None,
        "reliable_sobel_mae": None,
        "reliable_input_change": None,
        "corrupted_psnr": None,
    }
    if reliable.any():
        metrics["reliable_gt_mae"] = float(rgb_absolute_error[reliable].mean())
        metrics["reliable_sobel_mae"] = float(gradient_error[reliable].mean())
        metrics["reliable_input_change"] = float(np.abs(pred[reliable] - x[reliable]).mean())
    if corrupted.any():
        mse = float(np.mean(rgb_error[corrupted] ** 2, dtype=np.float64))
        metrics["corrupted_psnr"] = -10 * math.log10(mse) if mse > 0 else math.inf
    return metrics
