"""Parallel experiment runner + aggregation."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import features, pipeline, splits
from .metrics import classification_metrics, CLASS_NAMES

CACHE = os.environ.get("ESPCL_CACHE", str(Path(__file__).resolve().parents[1] / "data" / "feature_cache.npz"))


def _job(job):
    import torch
    torch.set_num_threads(1)
    X, y, esp, _ = features.load_cache(CACHE, job.get("features", "A+H"))
    P = protocols(y, esp, job.get("split_seed", 0))
    fold = P[job["protocol"]][job["fold"]]
    splits.check_no_leakage(fold, esp)
    r = pipeline.run(X, y, esp, fold, job["method"], seed=job["seed"], cfg=job.get("cfg"),
                     p7_mode=job.get("p7_mode"), eval_on=job.get("eval_on", "test"))
    r.update({"features": job.get("features", "A+H"), "tag": job.get("tag", ""),
              "cfg": json.dumps(job.get("cfg", {}), sort_keys=True), "eval_on": job.get("eval_on", "test")})
    if r["protocol"] != job["protocol"]:
        r["protocol"] = job["protocol"]
    return r


_PCACHE = {}


def protocols(y, esp, seed=0):
    if seed not in _PCACHE:
        _PCACHE[seed] = splits.all_protocols(y, esp, seed)
    return _PCACHE[seed]


def run_jobs(jobs, out_path, n_jobs=4):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_job)(j) for j in jobs)
    with open(out_path, "a") as f:
        for r in res:
            f.write(json.dumps(r, default=float) + "\n")
    return res


def load_results(path):
    rows = [json.loads(l) for l in open(path)]
    return pd.DataFrame(rows)


KEYS = ["accuracy", "macro_f1", "balanced_accuracy", "normal_fpr"] + \
       [f"recall_{c.lower().replace(' ', '_')}" for c in CLASS_NAMES]


def pooled(df, group=("tag", "protocol", "method", "features", "p7_mode", "cfg")):
    """Pool predictions over the folds of one run (per seed), compute metrics, then mean/std
    over seeds. Pooling is the right estimator for LOPO-style protocols where single folds lack
    classes; per-fold NaN masking is still applied inside each fold-level metric."""
    group = list(group)
    out = []
    for key, g in df.groupby(group + ["seed"], dropna=False):
        yt = np.concatenate(g["y_true"].map(np.asarray).to_list())
        yp = np.concatenate(g["y_pred"].map(np.asarray).to_list())
        m = classification_metrics(yt, yp)
        rec = dict(zip(group + ["seed"], key))
        rec.update({k: m[k] for k in KEYS})
        for k in ["bwt", "forgetting", "avg_incremental_acc", "time_s"]:
            if k in g:
                rec[k] = float(np.nanmean(g[k].astype(float))) if g[k].notna().any() else np.nan
        rec["n_folds"] = len(g)
        out.append(rec)
    d = pd.DataFrame(out)
    agg = d.groupby(group, dropna=False).agg({k: ["mean", "std"] for k in KEYS + ["bwt", "forgetting", "avg_incremental_acc", "time_s"] if k in d})
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index(), d


def per_fold(df, group=("tag", "protocol", "method", "features", "p7_mode", "cfg")):
    """Mean +- std over folds x seeds of fold-level metrics (NaN-masked)."""
    group = list(group)
    agg = df.groupby(group, dropna=False)[KEYS].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()
