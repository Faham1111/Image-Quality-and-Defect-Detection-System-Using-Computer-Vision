"""
Train the image-quality models:
  1. MultiOutputClassifier(RandomForest) over engineered features -> per-issue
     presence probability (blur, underexposure, overexposure, noise,
     corruption, defect).
  2. GradientBoostingRegressor -> overall quality_score (0-100).
  3. IsolationForest fit on "clean" samples only -> anomaly score, used as an
     extra signal for the "defect" / out-of-distribution issue and to boost
     confidence calibration.

Run:  python -m app.ml.train
Artifacts are written to app/ml/artifacts/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor, IsolationForest
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, f1_score, mean_absolute_error, r2_score,
    confusion_matrix,
)

from .features import extract_features, features_to_vector, FEATURE_NAMES
from .synthetic_data import generate_dataset, ISSUE_TYPES

ARTIFACT_DIR = Path(__file__).parent / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

N_SAMPLES = 1800
SEED = 42


def build_dataset():
    print(f"Generating {N_SAMPLES} synthetic samples...")
    samples = generate_dataset(N_SAMPLES, seed=SEED)
    X, Y_issues, y_score, y_clean_mask = [], [], [], []
    for s in samples:
        feat = extract_features(s.image)
        X.append(features_to_vector(feat))
        Y_issues.append([1 if s.issues[i] > 0 else 0 for i in ISSUE_TYPES])
        y_score.append(s.quality_score)
        y_clean_mask.append(all(v == 0 for v in s.issues.values()))
    return (
        np.array(X), np.array(Y_issues), np.array(y_score),
        np.array(y_clean_mask),
    )


def main():
    t0 = time.time()
    X, Y_issues, y_score, clean_mask = build_dataset()
    print("Feature matrix:", X.shape)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    idx = np.arange(len(X))
    idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=SEED)

    X_train, X_test = X_scaled[idx_train], X_scaled[idx_test]
    Y_train, Y_test = Y_issues[idx_train], Y_issues[idx_test]
    yscore_train, yscore_test = y_score[idx_train], y_score[idx_test]

    # ---- Multi-label issue classifier ----
    print("Training multi-label issue classifier...")
    base_rf = RandomForestClassifier(
        n_estimators=250, max_depth=12, min_samples_leaf=2,
        class_weight="balanced", random_state=SEED, n_jobs=-1,
    )
    clf = MultiOutputClassifier(base_rf)
    clf.fit(X_train, Y_train)
    Y_pred = clf.predict(X_test)

    report = classification_report(Y_test, Y_pred, target_names=ISSUE_TYPES, zero_division=0, output_dict=True)
    f1_macro = f1_score(Y_test, Y_pred, average="macro", zero_division=0)
    per_label_confusion = {
        issue: confusion_matrix(Y_test[:, i], Y_pred[:, i]).tolist()
        for i, issue in enumerate(ISSUE_TYPES)
    }

    # ---- Quality score regressor ----
    print("Training quality-score regressor...")
    reg = GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05, random_state=SEED,
    )
    reg.fit(X_train, yscore_train)
    yscore_pred = reg.predict(X_test)
    mae = mean_absolute_error(yscore_test, yscore_pred)
    r2 = r2_score(yscore_test, yscore_pred)

    # ---- Anomaly detector on clean-only samples ----
    print("Training anomaly detector on clean samples...")
    X_clean = X_scaled[clean_mask]
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEED)
    iso.fit(X_clean)

    # quick sanity check: anomaly detector should flag most non-clean test samples
    non_clean_test_mask = Y_test.any(axis=1)
    if non_clean_test_mask.sum() > 0:
        anomaly_pred = iso.predict(X_test[non_clean_test_mask])
        anomaly_catch_rate = float((anomaly_pred == -1).mean())
    else:
        anomaly_catch_rate = None

    dt = time.time() - t0

    evaluation = {
        "n_samples": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "training_seconds": round(dt, 1),
        "issue_classifier": {
            "f1_macro": round(float(f1_macro), 4),
            "per_label_report": report,
            "per_label_confusion_matrix": per_label_confusion,
        },
        "quality_regressor": {
            "mae": round(float(mae), 2),
            "r2": round(float(r2), 4),
        },
        "anomaly_detector": {
            "catch_rate_on_non_clean_test_samples": anomaly_catch_rate,
            "contamination": 0.05,
        },
        "feature_names": FEATURE_NAMES,
        "issue_types": ISSUE_TYPES,
    }

    print(json.dumps({
        "f1_macro": evaluation["issue_classifier"]["f1_macro"],
        "regressor_mae": evaluation["quality_regressor"]["mae"],
        "regressor_r2": evaluation["quality_regressor"]["r2"],
        "anomaly_catch_rate": anomaly_catch_rate,
    }, indent=2))

    # ---- Persist artifacts ----
    joblib.dump(scaler, ARTIFACT_DIR / "scaler.joblib")
    joblib.dump(clf, ARTIFACT_DIR / "issue_classifier.joblib")
    joblib.dump(reg, ARTIFACT_DIR / "quality_regressor.joblib")
    joblib.dump(iso, ARTIFACT_DIR / "anomaly_detector.joblib")
    with open(ARTIFACT_DIR / "evaluation_report.json", "w") as f:
        json.dump(evaluation, f, indent=2)
    with open(ARTIFACT_DIR / "meta.json", "w") as f:
        json.dump({
            "feature_names": FEATURE_NAMES,
            "issue_types": ISSUE_TYPES,
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2)

    print(f"Done in {dt:.1f}s. Artifacts saved to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
