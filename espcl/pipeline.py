"""Run one (protocol fold, method, seed, config) experiment under scenario S1.

Scenario S1 (team's canonical class-incremental order):
    stage 0: Normal, Unbalance, Faulty sensor -> stage 1: Rubbing -> stage 2: Misalignment
Leakage rules enforced here:
  * the scaler is fitted on stage-0 training rows only (CL) or all training rows (joint);
  * the validation pump is never used for training; it is only read by the tuning script;
  * test rows are only used for prediction;
  * P7 calibration rows come from the target pump and are disjoint from its test rows.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.preprocessing import StandardScaler

from . import methods as M
from .metrics import classification_metrics, stage_score, cl_summary

S1 = [[0, 1, 2], [3], [4]]


def pump_baseline(X, y, esp, rows, normal_rows_by_pump=None):
    """Per-pump baseline normalisation: subtract the median feature vector of that pump's Normal
    samples. For training pumps the Normal rows are labelled training rows; for the target pump
    they are its K calibration Normal rows (P7)."""
    Xn = X.copy()
    for p in np.unique(esp[rows]):
        r = rows[esp[rows] == p]
        ref = normal_rows_by_pump.get(int(p)) if normal_rows_by_pump else None
        if ref is None:
            ref = r[y[r] == 0]
        if len(ref) == 0:
            continue
        Xn[r] = X[r] - np.median(X[ref], axis=0)
    return Xn


def run(X, y, esp, fold, method, seed=0, stages=S1, cfg=None, p7_mode=None, return_preds=True,
        eval_on="test"):
    cfg = dict(cfg or {})
    t0 = time.time()
    if eval_on == "val":  # tuning: score on the validation pump, never on test
        fold = dict(fold, test=fold["val"], test_pumps=fold["val_pumps"])
    tr, te = fold["train"], fold["test"]
    calib = fold.get("calib", np.zeros(0, int))
    Xw = X
    if p7_mode in ("pbn", "pbn+fewshot"):
        tgt = fold["test_pumps"][0]
        cal_norm = calib[y[calib] == 0]
        rows = np.concatenate([tr, te, calib])
        Xw = X.copy()
        Xw[tr] = pump_baseline(X, y, esp, tr)[tr]
        ref = {int(tgt): cal_norm}
        tc = np.concatenate([te, calib])
        Xw[tc] = pump_baseline(X, y, esp, tc, ref)[tc]

    joint = method in M.JOINT_METHODS
    if joint:
        fit_rows = tr
    else:
        fit_rows = tr[np.isin(y[tr], stages[0])]
    scaler = StandardScaler().fit(Xw[fit_rows])
    Z = np.clip(scaler.transform(Xw), -10, 10).astype(np.float32)

    learner = M.build(method, X.shape[1], seed=seed, **cfg)
    K = len(stages)
    R = np.full((K, K), np.nan)
    if joint:
        learner.fit_stage(Z[tr], y[tr], sorted(set(sum(stages, []))))
        pred = learner.predict(Z[te])
        for j, cls in enumerate(stages):
            R[K - 1, j] = stage_score(y[te], pred, cls)
    else:
        seen = []
        for i, cls in enumerate(stages):
            rows = tr[np.isin(y[tr], cls)]
            if len(rows) == 0:
                continue
            seen += cls
            learner.fit_stage(Z[rows], y[rows], cls)
            m = np.isin(y[te], seen)
            pred_i = learner.predict(Z[te][m])
            for j in range(i + 1):
                R[i, j] = stage_score(y[te][m], pred_i, stages[j])
    if p7_mode == "pbn+fewshot" and len(calib):
        learner.calibrate(Z[calib], y[calib])
    pred = learner.predict(Z[te])
    res = classification_metrics(y[te], pred)
    if not joint:
        R[K - 1] = [stage_score(y[te], pred, stages[j]) for j in range(K)]
        res.update(cl_summary(R))
    res.update({
        "protocol": fold["protocol"], "fold": fold["fold"], "method": method, "seed": seed,
        "p7_mode": p7_mode or "", "test_pumps": str(fold["test_pumps"]),
        "R": R.tolist(), "time_s": time.time() - t0,
        "memory": cfg.get("mem", 0) if getattr(learner, "uses_memory", False) else 0,
        "loss": cfg.get("loss", "") if isinstance(learner, M.NeuralLearner) else "n/a",
    })
    if return_preds:
        res["y_true"] = y[te].tolist(); res["y_pred"] = pred.tolist(); res["test_idx"] = te.tolist()
    return res
