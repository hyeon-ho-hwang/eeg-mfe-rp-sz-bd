#!/usr/bin/env python3
"""Synthetic end-to-end demo for the Translational Psychiatry (2025) LOOCV pipeline.

Generates 114 synthetic subjects (65 Class 1 vs. 49 Class 0) across 48 features
(24 band-scale MFE + 24 regional relative power) and runs a nested
LOOCV Fisher-score + balanced Sigmoid-SVM workflow.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from loocv_fisher_svm import run_nested_loocv


def main() -> None:
    rng = np.random.default_rng(42)
    n_pos, n_neg = 65, 49
    y = np.array([1] * n_pos + [0] * n_neg, dtype=int)
    n_total = n_pos + n_neg

    regions = [
        "LeftFrontal",
        "RightFrontal",
        "LeftCentral",
        "RightCentral",
        "LeftParietal",
        "RightParietal",
    ]
    bands = ["theta", "alpha", "beta", "gamma"]
    feature_names = [f"{r}_{b}_FuzzyEn" for r in regions for b in bands]
    feature_names += [f"{r}_{b}_RP" for r in regions for b in bands]

    X = rng.normal(0.0, 1.0, size=(n_total, len(feature_names)))
    theta_idx = [i for i, name in enumerate(feature_names) if "_theta_" in name]
    for j in theta_idx:
        X[y == 1, j] += 0.65

    best = run_nested_loocv(X, y, feature_names, max_features=20, C=1.0)
    print("=== Synthetic Demo: Translational Psychiatry (2025) LOOCV Fisher-SVM ===")
    print(f"Samples: {n_total} (Class 1: {n_pos}, Class 0: {n_neg}) | Features: {len(feature_names)}")
    print(
        f"Nested LOOCV, median k={np.median(best.selected_sizes):g} | Accuracy={best.accuracy:.3f} | "
        f"Sensitivity={best.sensitivity:.3f} | Specificity={best.specificity:.3f} | "
        f"Cohen's kappa={best.cohen_kappa:.3f}"
    )


if __name__ == "__main__":
    main()
