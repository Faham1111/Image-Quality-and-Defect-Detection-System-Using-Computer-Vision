"""
Inference pipeline: image bytes -> structured quality analysis result.

Combines:
  - RandomForest multi-label classifier (per-issue probability)
  - GradientBoosting regressor (overall 0-100 quality score)
  - IsolationForest anomaly score (extra evidence for "defect" + confidence
    calibration; also used to catch out-of-distribution inputs the
    classifier wasn't trained to recognize)
  - Rule-based, feature-level explanations (interpretable statistics) for
    each flagged issue, satisfying the explainability requirement without
    depending on a CNN / Grad-CAM.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import joblib
from PIL import Image
import cv2

from .features import extract_features, features_to_vector, FEATURE_NAMES

ARTIFACT_DIR = Path(__file__).parent / "artifacts"
ISSUE_TYPES = ["blur", "underexposure", "overexposure", "noise", "corruption", "defect"]

# Threshold for flagging an issue "present" from predicted probability
FLAG_THRESHOLD = 0.5

# Per-issue reference feature + human-readable explanation template.
# (feature_name, "low"/"high" meaning issue-triggering direction, template)
_EXPLAIN_MAP = {
    "blur": [
        ("laplacian_var", "low", "Low edge-sharpness variance ({val:.1f}); sharp images typically score much higher."),
        ("highfreq_energy_ratio", "low", "Low high-frequency energy ratio ({val:.3f}), consistent with softened detail."),
    ],
    "underexposure": [
        ("brightness_mean", "low", "Mean brightness is low ({val:.2f} of 1.0)."),
        ("dark_pixel_ratio", "high", "{val:.1%} of pixels are near-black (<25/255)."),
    ],
    "overexposure": [
        ("brightness_mean", "high", "Mean brightness is high ({val:.2f} of 1.0)."),
        ("bright_pixel_ratio", "high", "{val:.1%} of pixels are near-white (>230/255)."),
    ],
    "noise": [
        ("noise_std", "high", "High residual noise after median filtering (std={val:.2f})."),
    ],
    "corruption": [
        ("uniform_block_ratio", "high", "{val:.1%} of local 16x16 blocks are unnaturally flat, suggesting corrupted/blocked regions."),
        ("channel_imbalance", "high", "Large color-channel imbalance ({val:.1f}), consistent with data corruption."),
    ],
    "defect": [
        ("edge_density", "high", "Unusually high edge density ({val:.3f}), consistent with scratches/lines/artifacts."),
    ],
}

_SEVERITY_BANDS = [(0.5, "low"), (0.75, "medium"), (1.01, "high")]


def _severity_from_prob(p: float) -> str:
    for upper, label in _SEVERITY_BANDS:
        if p < upper:
            return label
    return "high"


class QualityModel:
    def __init__(self):
        self.scaler = joblib.load(ARTIFACT_DIR / "scaler.joblib")
        self.classifier = joblib.load(ARTIFACT_DIR / "issue_classifier.joblib")
        self.regressor = joblib.load(ARTIFACT_DIR / "quality_regressor.joblib")
        self.anomaly = joblib.load(ARTIFACT_DIR / "anomaly_detector.joblib")
        with open(ARTIFACT_DIR / "meta.json") as f:
            self.meta = json.load(f)

    @staticmethod
    def load_image(file_bytes: bytes) -> np.ndarray:
        """Validate & decode uploaded bytes into a BGR numpy array.
        Raises ValueError on invalid/corrupted/unreadable images."""
        try:
            pil_img = Image.open(io.BytesIO(file_bytes))
            pil_img.verify()  # structural check
        except Exception as e:
            raise ValueError(f"File is not a valid, readable image: {e}")

        # re-open after verify() (verify() invalidates the file pointer/object)
        try:
            pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        except Exception as e:
            raise ValueError(f"Could not decode image data: {e}")

        arr = np.array(pil_img)
        if arr.size == 0 or arr.shape[0] < 8 or arr.shape[1] < 8:
            raise ValueError("Image is empty or too small to analyze.")
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def predict(self, img_bgr: np.ndarray) -> dict:
        feat = extract_features(img_bgr)
        x = features_to_vector(feat).reshape(1, -1)
        x_scaled = self.scaler.transform(x)

        # per-issue probabilities from the multi-label RF
        proba_list = self.classifier.predict_proba(x_scaled)  # list of (1,2) arrays per label
        issue_probs = {}
        for i, issue in enumerate(ISSUE_TYPES):
            classes = self.classifier.estimators_[i].classes_
            p_arr = proba_list[i][0]
            p_positive = float(p_arr[list(classes).index(1)]) if 1 in classes else 0.0
            issue_probs[issue] = p_positive

        # anomaly score as extra defect evidence (higher = more anomalous)
        anomaly_raw = -self.anomaly.score_samples(x_scaled)[0]  # invert so higher = more anomalous
        anomaly_flag = self.anomaly.predict(x_scaled)[0] == -1

        # if the anomaly detector fires strongly but the classifier didn't
        # flag anything, boost "defect" confidence (catches unseen/OOD cases)
        if anomaly_flag and issue_probs["defect"] < FLAG_THRESHOLD:
            issue_probs["defect"] = max(issue_probs["defect"], 0.55)

        quality_score = float(np.clip(self.regressor.predict(x_scaled)[0], 0, 100))

        issues = []
        for issue in ISSUE_TYPES:
            p = issue_probs[issue]
            if p >= FLAG_THRESHOLD:
                reasons = []
                for fname, direction, template in _EXPLAIN_MAP.get(issue, []):
                    reasons.append(template.format(val=feat[fname]))
                issues.append({
                    "type": issue,
                    "severity": _severity_from_prob(p),
                    "confidence": round(p, 3),
                    "explanation": reasons,
                })

        issues.sort(key=lambda x: x["confidence"], reverse=True)

        if quality_score >= 75 and not any(i["severity"] == "high" for i in issues):
            label = "ACCEPTABLE"
        elif quality_score >= 40:
            label = "DEGRADED"
        else:
            label = "DEFECTIVE"
        # a single high-confidence corruption/defect always forces at least DEGRADED
        if label == "ACCEPTABLE" and any(i["type"] in ("corruption", "defect") for i in issues):
            label = "DEGRADED"

        return {
            "quality_score": round(quality_score, 1),
            "quality_label": label,
            "issues": issues,
            "features": {k: round(v, 4) for k, v in feat.items()},
            "anomaly_score": round(float(anomaly_raw), 4),
            "is_anomalous": bool(anomaly_flag),
        }


_model_singleton: QualityModel | None = None


def get_model() -> QualityModel:
    global _model_singleton
    if _model_singleton is None:
        _model_singleton = QualityModel()
    return _model_singleton
