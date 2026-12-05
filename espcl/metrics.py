"""Evaluation metrics with strict masking of undefined quantities.

Rule (supervisor, P3): when a class is absent from a test fold, its recall is 0/0 and is
recorded as NaN. It is never imputed as 0.0 or 1.0. Macro scores average only over classes
that are defined (present in y_true for recall; present in y_true for F1).
"""
from __future__ import annotations

import numpy as np

CLASS_NAMES = ["Normal", "Unbalance", "Faulty sensor", "Rubbing", "Misalignment"]
N_CLASSES = len(CLASS_NAMES)
NORMAL = 0


def confusion(y_true, y_pred, n=N_CLASSES):
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return cm


def per_class_recall(cm):
    support = cm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.where(support > 0, np.diag(cm) / np.maximum(support, 1), np.nan)
    return rec


def per_class_f1(cm):
    tp = np.diag(cm).astype(float)
    support = cm.sum(1)
    predicted = cm.sum(0)
    f1 = np.full(cm.shape[0], np.nan)
    for c in range(cm.shape[0]):
        if support[c] == 0:
            continue  # undefined for absent class -> masked
        denom = support[c] + predicted[c]
        f1[c] = 2 * tp[c] / denom if denom > 0 else 0.0
    return f1


def classification_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, int)
    y_pred = np.asarray(y_pred, int)
    cm = confusion(y_true, y_pred)
    rec = per_class_recall(cm)
    f1 = per_class_f1(cm)
    n_normal = cm[NORMAL].sum()
    out = {
        "n": int(len(y_true)),
        "accuracy": float(np.trace(cm) / max(len(y_true), 1)),
        "macro_f1": float(np.nanmean(f1)) if np.any(~np.isnan(f1)) else np.nan,
        "balanced_accuracy": float(np.nanmean(rec)) if np.any(~np.isnan(rec)) else np.nan,
        "normal_fpr": float(1 - cm[NORMAL, NORMAL] / n_normal) if n_normal > 0 else np.nan,
        "n_classes_present": int((cm.sum(1) > 0).sum()),
    }
    for c, name in enumerate(CLASS_NAMES):
        key = name.lower().replace(" ", "_")
        out[f"recall_{key}"] = float(rec[c])  # NaN if absent
        out[f"f1_{key}"] = float(f1[c])
    out["confusion"] = cm.tolist()
    return out


def stage_score(y_true, y_pred, classes):
    """R[i, j] entry: mean recall over the classes of stage j that are present in the test set."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    recs = []
    for c in classes:
        m = y_true == c
        if m.sum() > 0:
            recs.append(float((y_pred[m] == c).mean()))
    return float(np.mean(recs)) if recs else np.nan


def cl_summary(R):
    """BWT, forgetting and average incremental accuracy from an R matrix (NaN-aware)."""
    R = np.asarray(R, float)
    K = R.shape[0]
    bwt = [R[K - 1, i] - R[i, i] for i in range(K - 1) if not (np.isnan(R[K - 1, i]) or np.isnan(R[i, i]))]
    forg = []
    for j in range(K - 1):
        past = R[j:K - 1, j]
        past = past[~np.isnan(past)]
        if len(past) and not np.isnan(R[K - 1, j]):
            forg.append(max(0.0, past.max() - R[K - 1, j]))
    avg_inc = [np.nanmean(R[i, : i + 1]) for i in range(K) if np.any(~np.isnan(R[i, : i + 1]))]
    return {
        "bwt": float(np.mean(bwt)) if bwt else np.nan,
        "forgetting": float(np.mean(forg)) if forg else np.nan,
        "avg_incremental_acc": float(np.mean(avg_inc)) if avg_inc else np.nan,
    }
