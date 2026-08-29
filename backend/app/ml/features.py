"""
Engineered image-quality feature extraction.

All features are computed from a BGR uint8 numpy array (OpenCV convention).
Feature order defined by FEATURE_NAMES is the contract used everywhere else
(training, inference) -- do not reorder without retraining.
"""
from __future__ import annotations

import numpy as np
import cv2

FEATURE_NAMES = [
    "laplacian_var",        # sharpness (blur <-> low value)
    "highfreq_energy_ratio",# sharpness, complementary FFT-based measure
    "brightness_mean",      # exposure
    "brightness_std",
    "dark_pixel_ratio",     # underexposure indicator
    "bright_pixel_ratio",   # overexposure indicator
    "contrast",             # global contrast (std of luminance)
    "noise_std",            # residual noise after median filtering
    "edge_density",         # fraction of Canny edge pixels
    "colorfulness",         # Hasler & Susstrunk colorfulness metric
    "entropy",              # Shannon entropy of luminance histogram
    "uniform_block_ratio",  # fraction of near-zero-variance local blocks (corruption)
    "channel_imbalance",    # abs difference between channel means (color-cast/corruption)
    "saturation_clip_ratio",# fraction of fully-saturated (0 or 255) pixels across channels
]


def _resize_max_dim(img: np.ndarray, max_dim: int = 512) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _colorfulness(img_bgr: np.ndarray) -> float:
    b, g, r = cv2.split(img_bgr.astype("float32"))
    rg = r - g
    yb = 0.5 * (r + g) - b
    std_rg, mean_rg = rg.std(), rg.mean()
    std_yb, mean_yb = yb.std(), yb.mean()
    std_root = np.sqrt(std_rg ** 2 + std_yb ** 2)
    mean_root = np.sqrt(mean_rg ** 2 + mean_yb ** 2)
    return float(std_root + 0.3 * mean_root)


def _entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-9)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist)))


def _highfreq_energy_ratio(gray: np.ndarray) -> float:
    f = np.fft.fft2(gray.astype("float32"))
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    r = min(h, w) // 6
    mask = np.ones((h, w), dtype=bool)
    y, x = np.ogrid[:h, :w]
    mask_low = (x - cx) ** 2 + (y - cy) ** 2 <= r * r
    total = mag.sum() + 1e-9
    high = mag[~mask_low].sum()
    return float(high / total)


def _uniform_block_ratio(gray: np.ndarray, block: int = 16, thresh: float = 2.0) -> float:
    h, w = gray.shape
    h2, w2 = (h // block) * block, (w // block) * block
    if h2 == 0 or w2 == 0:
        return 0.0
    cropped = gray[:h2, :w2].astype("float32")
    blocks = cropped.reshape(h2 // block, block, w2 // block, block).swapaxes(1, 2)
    variances = blocks.reshape(-1, block * block).var(axis=1)
    return float((variances < thresh).mean())


def extract_features(img_bgr: np.ndarray) -> dict:
    """Extract the full engineered feature set from a BGR image array."""
    img_bgr = _resize_max_dim(img_bgr)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    highfreq_energy_ratio = _highfreq_energy_ratio(gray)

    brightness_mean = gray.mean() / 255.0
    brightness_std = gray.std() / 255.0
    dark_pixel_ratio = float((gray < 25).mean())
    bright_pixel_ratio = float((gray > 230).mean())
    contrast = float(gray.std())

    median = cv2.medianBlur(gray, 3)
    noise_std = float((gray.astype("float32") - median.astype("float32")).std())

    edges = cv2.Canny(gray, 100, 200)
    edge_density = float((edges > 0).mean())

    colorfulness = _colorfulness(img_bgr)
    entropy = _entropy(gray)
    uniform_block_ratio = _uniform_block_ratio(gray)

    b, g, r = cv2.split(img_bgr.astype("float32"))
    channel_imbalance = float(np.max([abs(b.mean() - g.mean()), abs(g.mean() - r.mean()), abs(b.mean() - r.mean())]))
    saturation_clip_ratio = float(((img_bgr == 0) | (img_bgr == 255)).mean())

    return {
        "laplacian_var": float(laplacian_var),
        "highfreq_energy_ratio": float(highfreq_energy_ratio),
        "brightness_mean": float(brightness_mean),
        "brightness_std": float(brightness_std),
        "dark_pixel_ratio": dark_pixel_ratio,
        "bright_pixel_ratio": bright_pixel_ratio,
        "contrast": contrast,
        "noise_std": noise_std,
        "edge_density": edge_density,
        "colorfulness": colorfulness,
        "entropy": entropy,
        "uniform_block_ratio": uniform_block_ratio,
        "channel_imbalance": channel_imbalance,
        "saturation_clip_ratio": saturation_clip_ratio,
    }


def features_to_vector(feat: dict) -> np.ndarray:
    return np.array([feat[name] for name in FEATURE_NAMES], dtype="float64")
