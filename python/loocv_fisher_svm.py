#!/usr/bin/env python3
"""LOOCV Fisher-score + balanced Sigmoid-SVM classification pipeline.

Implements the diagnostic classification protocol described in:
Hwang, H.-H., Choi, K.-M., Kim, S., & Lee, S.-H. (2025).
Machine learning-based differentiation of schizophrenia and bipolar disorder
using multiscale fuzzy entropy and relative power from resting-state EEG.
Translational Psychiatry, 15, 144. https://doi.org/10.1038/s41398-025-03354-y

Standardization and Fisher-score feature ranking are fitted strictly within each
LOOCV training fold. The CLI selects k by inner stratified validation. The alternative outer sweep
is exploratory because the same outcomes are used to select and report k.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.svm import SVC


@dataclass
class SubsetResult:
    n_features: int
    accuracy: float
    balanced_accuracy: float
    sensitivity: float
    specificity: float
    cohen_kappa: float
    selection_frequency: Dict[str, int]


def compute_fisher_scores(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Compute univariate Fisher discriminant scores strictly on training data.

    For each feature j:
        F_j = sum_c n_c * (mu_{c,j} - mu_j)^2 / sum_c n_c * var_{c,j}
    """
    overall_mean = np.mean(X_train, axis=0)
    between_var = np.zeros(X_train.shape[1], dtype=float)
    within_var = np.zeros(X_train.shape[1], dtype=float)

    for cls in np.unique(y_train):
        Xc = X_train[y_train == cls]
        nc = Xc.shape[0]
        if nc == 0:
            continue
        cls_mean = np.mean(Xc, axis=0)
        between_var += nc * (cls_mean - overall_mean) ** 2
        within_var += nc * np.var(Xc, axis=0)

    return between_var / np.maximum(within_var, 1e-12)


def run_loocv_fisher_svm(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    max_features: int = 20,
    C: float = 1.0,
    kernel: str = "sigmoid",
) -> Tuple[List[SubsetResult], SubsetResult]:
    """Exploratory sweep across subset sizes.

    Selecting the maximum on the same LOOCV predictions can overestimate performance.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected a vector of exact binary labels.")
    y = y.astype(int)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Input feature matrix X must be a non-empty 2D array.")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"Row mismatch between X ({X.shape[0]}) and y ({y.shape[0]}).")
    if not np.all(np.isfinite(X)):
        raise ValueError("Input feature matrix X contains NaN or infinite values.")
    if len(feature_names) != X.shape[1]:
        raise ValueError(f"Expected {X.shape[1]} feature names, received {len(feature_names)}.")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("feature_names must contain unique identifiers.")
    if not isinstance(max_features, (int, np.integer)) or max_features < 1:
        raise ValueError("max_features must be >= 1.")
    if C <= 0 or not np.isfinite(C):
        raise ValueError("Regularization parameter C must be finite and > 0.")

    unique_classes, counts = np.unique(y, return_counts=True)
    if set(unique_classes.tolist()) != {0, 1}:
        raise ValueError(f"Binary labels must be {{0, 1}}, received {unique_classes.tolist()}.")
    if np.any(counts < 2):
        raise ValueError("Each class requires at least 2 observations for LOOCV.")

    n_samples, n_total_features = X.shape
    k_max = min(int(max_features), n_total_features)

    loo = LeaveOneOut()
    fold_cache = []
    # Fit standardization and Fisher discriminant ranking strictly within each training fold.
    for train_idx, test_idx in loo.split(X):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te = X[test_idx]

        mu = np.mean(X_tr, axis=0)
        sd = np.std(X_tr, axis=0)
        sd = np.where(sd > 0.0, sd, 1.0)
        X_tr_z = (X_tr - mu) / sd
        X_te_z = (X_te - mu) / sd

        f_scores = compute_fisher_scores(X_tr_z, y_tr)
        ranking = np.argsort(-np.nan_to_num(f_scores, nan=-np.inf), kind="mergesort")
        fold_cache.append((X_tr_z, y_tr, X_te_z, int(test_idx[0]), ranking))

    results: List[SubsetResult] = []
    for k in range(1, k_max + 1):
        y_pred = np.zeros(n_samples, dtype=int)
        freq = {name: 0 for name in feature_names}

        for X_tr_z, y_tr, X_te_z, te_idx, ranking in fold_cache:
            top_idx = ranking[:k]
            for idx in top_idx:
                freq[feature_names[idx]] += 1

            clf = SVC(kernel=kernel, C=C, class_weight="balanced")
            clf.fit(X_tr_z[:, top_idx], y_tr)
            y_pred[te_idx] = int(clf.predict(X_te_z[:, top_idx])[0])

        tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
        acc = (tp + tn) / max(n_samples, 1)
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        bacc = balanced_accuracy_score(y, y_pred)
        kappa = cohen_kappa_score(y, y_pred)

        results.append(
            SubsetResult(
                n_features=k,
                accuracy=float(acc),
                balanced_accuracy=float(bacc),
                sensitivity=float(sens),
                specificity=float(spec),
                cohen_kappa=float(kappa),
                selection_frequency=freq,
            )
        )

    best = max(results, key=lambda r: (r.accuracy, r.balanced_accuracy))
    return results, best


def _read_local_table(path, sheet=None):
    """Reject ambiguous headers before pandas can rename repeated columns."""
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise ValueError("A local CSV or Excel file is required.")
    if path.lower().endswith((".xlsx", ".xls")):
        reader = pd.read_excel
        opts = {"sheet_name": sheet if sheet is not None else 0}
    elif path.lower().endswith(".csv"):
        reader = pd.read_csv
        opts = {}
    else:
        raise ValueError("Supported formats are CSV, XLSX and XLS.")
    header = reader(path, **opts, header=None, nrows=1, keep_default_na=False).iloc[0]
    names = [str(value).strip() for value in header]
    if (any(not name or name.startswith(("=", "+", "-", "@")) for name in names)
            or len({name.casefold() for name in names}) != len(names)):
        raise ValueError("Use unique, nonempty plain-text column names.")
    frame = reader(path, **opts, dtype=object)
    if frame.empty or frame.shape[1] != len(names) or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Empty table or inconsistent column count.")
    frame.columns = names
    return frame


def _validate_features(frame, names):
    metadata = {"id", "group", "label", "target", "class", "subject", "subjectid",
                "participantid", "patientid", "diagnosis", "outcome", "filename",
                "recordid", "sessionid", "segmentid", "index", "patient", "name", "email"}
    for name in names:
        key = "".join(c for c in str(name).casefold() if c.isalnum())
        if key in metadata or key.startswith("unnamed"):
            raise ValueError("Possible identifier or outcome in features. Select predictors explicitly.")
    numeric = frame[names].apply(pd.to_numeric, errors="raise")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    if not names or np.isinf(values).any() or np.isnan(values).all(axis=0).any():
        raise ValueError("Predictors must be numeric with no infinite or entirely missing columns.")
    return numeric


def run_nested_loocv(X, y, feature_names, max_features=20, C=1.0, kernel="sigmoid", seed=42):
    """Select k by stratified inner CV and evaluate once per held-out participant."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all() or min(np.sum(y == 0), np.sum(y == 1)) < 3:
        raise ValueError("Nested LOOCV requires at least three observations per binary class.")
    if X.ndim != 2 or X.shape != (len(y), len(feature_names)) or not np.isfinite(X).all():
        raise ValueError("Supply a finite feature matrix aligned with labels and feature names.")
    if not isinstance(max_features, (int, np.integer)) or max_features < 1 or not X.shape[1]:
        raise ValueError("The number of features must be positive.")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Feature names must be unique.")
    y = y.astype(int)
    k_max = min(max_features, X.shape[1])
    predictions = np.empty_like(y)
    frequency = dict.fromkeys(feature_names, 0)
    sizes = []

    def predict(train, test, k_values):
        mu, sd = X[train].mean(axis=0), X[train].std(axis=0)
        sd[sd == 0] = 1
        z = (X[train] - mu) / sd
        z_test = (X[test] - mu) / sd
        order = np.argsort(-compute_fisher_scores(z, y[train]), kind="stable")
        for k in k_values:
            subset = order[:k]
            clf = SVC(kernel=kernel, C=C, class_weight="balanced")
            clf.fit(z[:, subset], y[train])
            yield k, subset, clf.predict(z_test[:, subset])

    for train, test in LeaveOneOut().split(X):
        inner = StratifiedKFold(min(3, np.bincount(y[train]).min()), shuffle=True, random_state=seed)
        held = np.empty((k_max, len(train)), dtype=int)
        for a, b in inner.split(X[train], y[train]):
            for k, _, pred in predict(train[a], train[b], range(1, k_max + 1)):
                held[k - 1, b] = pred
        idx = max(range(k_max), key=lambda j: (
            np.mean(held[j] == y[train]), balanced_accuracy_score(y[train], held[j])
        ))
        k, subset, predictions[test] = next(predict(train, test, [idx + 1]))
        sizes.append(k)
        for j in subset:
            frequency[feature_names[j]] += 1
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return NestedResult(
        selected_sizes=tuple(sizes), accuracy=float(np.mean(y == predictions)),
        balanced_accuracy=float(balanced_accuracy_score(y, predictions)),
        sensitivity=float(tp / (tp + fn)), specificity=float(tn / (tn + fp)),
        cohen_kappa=float(cohen_kappa_score(y, predictions)), selection_frequency=frequency,
    )


@dataclass
class NestedResult:
    selected_sizes: Tuple[int, ...]
    accuracy: float
    balanced_accuracy: float
    sensitivity: float
    specificity: float
    cohen_kappa: float
    selection_frequency: Dict[str, int]


def main() -> None:

    parser = argparse.ArgumentParser(
        description="LOOCV Fisher-score + balanced Sigmoid-SVM classifier."
    )
    parser.add_argument("--input", required=True, help="CSV or Excel feature table.")
    parser.add_argument("--label-col", default="Group", help="Binary target column (0/1).")
    parser.add_argument("--id-col", default="ID", help="Required unique participant key, excluded from predictors.")
    parser.add_argument("--max-features", type=int, default=20, help="Maximum incremental subset size.")
    parser.add_argument("--C", type=float, default=1.0, help="SVM regularization parameter C.")
    parser.add_argument("--kernel", default="sigmoid", help="SVM kernel type (default: sigmoid).")
    args = parser.parse_args()

    df = _read_local_table(args.input)
    if args.id_col not in df or args.label_col not in df or args.id_col == args.label_col:
        raise ValueError("Specify distinct participant and label columns.")
    ids = df[args.id_col]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any() or ids.astype(str).str.strip().str.casefold().duplicated().any():
        raise ValueError("LOOCV requires one row per participant with a unique, nonempty identifier.")

    exclude = {args.label_col, args.id_col}
    feature_cols = [c for c in df.columns if c not in exclude]
    X_df = _validate_features(df, feature_cols)
    if X_df.isna().any().any():
        bad_cols = X_df.columns[X_df.isna().any()].tolist()
        raise ValueError(f"Non-numeric or missing values found in feature columns: {bad_cols}")

    y_series = pd.to_numeric(df[args.label_col], errors="coerce")
    if y_series.isna().any():
        raise ValueError(f"Non-numeric or missing values found in label column '{args.label_col}'.")

    X = X_df.to_numpy(dtype=float)
    y = y_series.to_numpy(dtype=float)

    best = run_nested_loocv(
        X, y, feature_cols, max_features=args.max_features, C=args.C, kernel=args.kernel
    )
    print(
        f"Nested LOOCV | Accuracy={best.accuracy:.4f} | "
        f"Sensitivity={best.sensitivity:.4f} | Specificity={best.specificity:.4f} | "
        f"BalancedAcc={best.balanced_accuracy:.4f} | Kappa={best.cohen_kappa:.4f}"
    )
    top_feats = sorted(best.selection_frequency.items(), key=lambda kv: kv[1], reverse=True)[: args.max_features]
    print("Top selected features (frequency across LOOCV folds):")
    for name, count in top_feats:
        print(f"  {name}: {count}/{len(y)}")


if __name__ == "__main__":
    main()
