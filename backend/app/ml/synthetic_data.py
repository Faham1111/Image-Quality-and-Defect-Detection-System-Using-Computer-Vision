"""
Synthetic training-data generation.

Because the assessment forbids external AI services and this environment has
no access to public image-dataset hosts, we generate a procedural corpus of
"clean" base images (smooth photographic-like gradients + shapes + mild
texture) and then apply *controlled, labelled* degradations: blur,
under/over-exposure, noise, corruption and composite "defect" cases. This is
the approach explicitly allowed by the assessment brief (section 8:
"generate controlled image-quality degradations from clean images").

Limitation (documented in README): procedural images approximate the
*statistical* structure real photos have (smooth regions + edges + texture)
well enough for engineered-feature-based quality assessment, but are not a
substitute for a real-photo corpus. See README "Limitations".
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import cv2

ISSUE_TYPES = ["blur", "underexposure", "overexposure", "noise", "corruption", "defect"]


@dataclass
class Sample:
    image: np.ndarray
    issues: dict = field(default_factory=dict)   # issue -> severity in {0,1,2,3} (0=none)
    quality_score: float = 100.0


def _make_base_image(size: int = 256, rng: random.Random = random) -> np.ndarray:
    """Procedurally generate a smooth, photo-like base image."""
    # Low-res random field upscaled with cubic interpolation -> smooth gradients
    small = np.random.randint(40, 220, (8, 8, 3), dtype=np.uint8)
    base = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC).astype("float32")

    # Overlay a few random geometric "objects" to create real edges
    n_shapes = rng.randint(3, 9)
    for _ in range(n_shapes):
        color = tuple(int(c) for c in np.random.randint(0, 255, 3))
        shape_type = rng.choice(["circle", "rect", "line"])
        if shape_type == "circle":
            center = (rng.randint(0, size), rng.randint(0, size))
            radius = rng.randint(10, size // 3)
            cv2.circle(base, center, radius, color, thickness=-1, lineType=cv2.LINE_AA)
        elif shape_type == "rect":
            p1 = (rng.randint(0, size), rng.randint(0, size))
            p2 = (rng.randint(0, size), rng.randint(0, size))
            cv2.rectangle(base, p1, p2, color, thickness=-1)
        else:
            p1 = (rng.randint(0, size), rng.randint(0, size))
            p2 = (rng.randint(0, size), rng.randint(0, size))
            cv2.line(base, p1, p2, color, thickness=rng.randint(1, 4))

    # Mild organic texture noise to avoid perfectly flat regions
    texture = np.random.normal(0, 4, base.shape).astype("float32")
    base = np.clip(base + texture, 0, 255)

    # Light smoothing so the base is "clean" (in-focus) by construction
    base = cv2.GaussianBlur(base, (3, 3), 0.6)
    return base.astype("uint8")


def _apply_blur(img, severity):
    k = {1: 3, 2: 7, 3: 15}[severity]
    return cv2.GaussianBlur(img, (k, k), 0)


def _apply_underexposure(img, severity):
    factor = {1: 0.6, 2: 0.4, 3: 0.2}[severity]
    return np.clip(img.astype("float32") * factor, 0, 255).astype("uint8")


def _apply_overexposure(img, severity):
    add = {1: 60, 2: 110, 3: 170}[severity]
    return np.clip(img.astype("float32") + add, 0, 255).astype("uint8")


def _apply_noise(img, severity):
    sigma = {1: 12, 2: 28, 3: 50}[severity]
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype("float32") + noise, 0, 255).astype("uint8")


def _apply_corruption(img, severity, rng):
    out = img.copy()
    h, w = out.shape[:2]
    n_blocks = {1: 1, 2: 3, 3: 6}[severity]
    for _ in range(n_blocks):
        bw, bh = rng.randint(w // 12, w // 4), rng.randint(h // 12, h // 4)
        x0, y0 = rng.randint(0, max(1, w - bw)), rng.randint(0, max(1, h - bh))
        mode = rng.choice(["solid", "noise", "shift"])
        if mode == "solid":
            out[y0:y0 + bh, x0:x0 + bw] = rng.choice([0, 255])
        elif mode == "noise":
            out[y0:y0 + bh, x0:x0 + bw] = np.random.randint(0, 255, (bh, bw, 3))
        else:
            shift = rng.randint(5, 20)
            out[y0:y0 + bh, x0:x0 + bw] = np.roll(out[y0:y0 + bh, x0:x0 + bw], shift, axis=0)
    # heavy jpeg-like compression artifact for higher severity
    if severity >= 2:
        quality = {2: 15, 3: 5}[severity]
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def _apply_defect(img, severity, rng):
    """Scratches / dead-pixel lines / lens-smudge style anomalies."""
    out = img.copy()
    h, w = out.shape[:2]
    n_lines = {1: 2, 2: 5, 3: 10}[severity]
    for _ in range(n_lines):
        p1 = (rng.randint(0, w), rng.randint(0, h))
        p2 = (rng.randint(0, w), rng.randint(0, h))
        cv2.line(out, p1, p2, (rng.randint(0, 255),) * 3, thickness=rng.randint(1, 3))
    if severity >= 2:
        # smudge: local heavy blur patch
        bw, bh = w // 3, h // 3
        x0, y0 = rng.randint(0, w - bw), rng.randint(0, h - bh)
        patch = out[y0:y0 + bh, x0:x0 + bw]
        out[y0:y0 + bh, x0:x0 + bw] = cv2.GaussianBlur(patch, (21, 21), 0)
    return out


_APPLY = {
    "blur": _apply_blur,
    "underexposure": _apply_underexposure,
    "overexposure": _apply_overexposure,
    "noise": _apply_noise,
}

# rough per-issue score deduction by severity, used to build a synthetic
# ground-truth quality_score target (0-100) for the regressor
_DEDUCTION = {
    "blur": {1: 12, 2: 30, 3: 55},
    "underexposure": {1: 10, 2: 28, 3: 50},
    "overexposure": {1: 10, 2: 28, 3: 50},
    "noise": {1: 10, 2: 25, 3: 45},
    "corruption": {1: 20, 2: 45, 3: 75},
    "defect": {1: 8, 2: 20, 3: 40},
}


def generate_sample(rng: random.Random) -> Sample:
    img = _make_base_image(rng=rng)
    issues = {k: 0 for k in ISSUE_TYPES}

    # Decide how many issues to apply to this sample (favor 0-1, allow multi-label)
    r = rng.random()
    if r < 0.30:
        n_issues = 0
    elif r < 0.65:
        n_issues = 1
    elif r < 0.90:
        n_issues = 2
    else:
        n_issues = 3

    chosen = rng.sample(ISSUE_TYPES, k=min(n_issues, len(ISSUE_TYPES)))
    for issue in chosen:
        severity = rng.randint(1, 3)
        issues[issue] = severity
        if issue == "corruption":
            img = _apply_corruption(img, severity, rng)
        elif issue == "defect":
            img = _apply_defect(img, severity, rng)
        else:
            img = _APPLY[issue](img, severity)

    quality_score = 100.0
    for issue, sev in issues.items():
        if sev > 0:
            quality_score -= _DEDUCTION[issue][sev]
    # small random jitter so the regressor doesn't overfit to exact deduction table
    quality_score += rng.uniform(-4, 4)
    quality_score = float(np.clip(quality_score, 0, 100))

    return Sample(image=img, issues=issues, quality_score=quality_score)


def generate_dataset(n_samples: int, seed: int = 42):
    rng = random.Random(seed)
    np.random.seed(seed)
    samples = [generate_sample(rng) for _ in range(n_samples)]
    return samples
