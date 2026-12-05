"""Few-shot (TEML) experiments.

Settings (all pump-isolated):
  FS1 fleet prototypes : LOPO; meta-train on training pumps; prototypes from all training-pump rows
  FS2 target K-shot    : P7 folds (same test rows as CL P7); prototypes from the target pump's
                         K=5 calibration shots for the classes it has, training-pump prototypes
                         for the classes it does not have
  FS3 novel fault      : Misalignment is never seen in meta-training (4 base classes); at test
                         time 5 Misalignment shots from the OTHER Misalignment pump are the only
                         Misalignment information. Test pumps 4 and 9 (P8).
Encoders/losses: teml+iio (plan), teml+iio+ce, teml+proto (ProtoNet), mlp+iio (no tokenisation).
Reference: LightGBM on A+H features under the same information.

Usage: python scripts/run_fewshot.py tune|test [n_jobs]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from espcl import features, splits  # noqa: E402
from espcl.metrics import classification_metrics  # noqa: E402

CACHE = ROOT / "data" / "feature_cache.npz"
CONFIGS = {
    "TEML (IIO)": dict(encoder="teml", loss="iio"),
    "TEML (IIO+CE)": dict(encoder="teml", loss="iio+ce"),
    "ProtoNet (TEE)": dict(encoder="teml", loss="proto"),
    "MLP-IIO (no MTST)": dict(encoder="mlp", loss="iio"),
}


def _std(X, rows):
    mu, sd = X[rows].mean(0), X[rows].std(0) + 1e-6
    return ((X - mu) / sd).astype(np.float32)


def lgbm(Xtr, ytr, seed):
    import lightgbm as lgb
    cnt = np.bincount(ytr, minlength=5).astype(float)
    w = (cnt.sum() / (cnt > 0).sum()) / np.maximum(cnt, 1)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=3,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                           n_jobs=1, verbose=-1)
    m.fit(Xtr, ytr, sample_weight=w[ytr])
    return m


def job(j):
    import torch
    torch.set_num_threads(1)
    from espcl import teml
    t0 = time.time()
    Xf, y, esp, _ = features.load_cache(CACHE, "FINE")
    Xa, _, _, _ = features.load_cache(CACHE, "A+H")
    setting, fid, method, seed = j["setting"], j["fold"], j["method"], j["seed"]
    if setting == "FS2":
        f = splits.p7(y, esp)[fid]
    else:
        f = splits.p3(y, esp)[fid]
    tr = f["train"]
    te = f["val"] if j.get("eval_on") == "val" else f["test"]
    base_tr = tr
    if setting == "FS3":
        base_tr = tr[y[tr] != 4]
        other = [p for p in (4, 9) if p not in f["test_pumps"]][0]
        mis_rows = tr[(y[tr] == 4) & (esp[tr] == other)]
        shots = np.random.RandomState(seed).choice(mis_rows, 5, replace=False)
    if method == "LightGBM (A+H)":
        Z = _std(Xa, base_tr)
        if setting == "FS1":
            m = lgbm(Z[tr], y[tr], seed)
        elif setting == "FS2":
            rows = np.concatenate([tr, f["calib"]]); m = lgbm(Z[rows], y[rows], seed)
        else:
            rows = np.concatenate([base_tr, shots]); m = lgbm(Z[rows], y[rows], seed)
        pred = m.predict(Z[te])
    else:
        cfg = dict(CONFIGS[method]); cfg.update(j.get("cfg", {}))
        Z = _std(Xf, base_tr)
        m = teml.FewShotLearner(seed=seed, **cfg).fit(Z[base_tr], y[base_tr])
        if setting == "FS1":
            m.set_support(Z[tr], y[tr])
        elif setting == "FS2":
            cal = f["calib"]
            have = set(np.unique(y[cal]).tolist())
            fill = tr[~np.isin(y[tr], list(have))]
            rows = np.concatenate([cal, fill]); m.set_support(Z[rows], y[rows])
        else:
            rows = np.concatenate([base_tr, shots]); m.set_support(Z[rows], y[rows])
        pred = m.predict(Z[te])
    r = classification_metrics(y[te], pred)
    r.update(setting=setting, fold=fid, method=method, seed=seed, test_pumps=str(f["test_pumps"]),
             eval_on=j.get("eval_on", "test"), cfg=json.dumps(j.get("cfg", {})), time_s=time.time() - t0,
             y_true=y[te].tolist(), y_pred=np.asarray(pred).tolist())
    return r


def run(jobs, out, n_jobs=4):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(job)(j) for j in jobs)
    with open(out, "a") as fh:
        for r in res:
            fh.write(json.dumps(r, default=float) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = []
    if mode == "tune2":  # second tuning round: only the new normalised configs, appended
        for fid in [0, 3, 5, 10]:
            for method in ["TEML (IIO)", "TEML (IIO+CE)", "MLP-IIO (no MTST)", "ProtoNet (TEE)"]:
                for cfg in [dict(episodes=1500, lam=0.1, alpha=1.0, normalize=True, scale=4.0),
                            dict(episodes=1500, lam=0.5, alpha=4.0, normalize=True, scale=4.0)]:
                    jobs.append(dict(setting="FS1", fold=fid, method=method, seed=0, cfg=cfg, eval_on="val"))
        out = ROOT / "results" / "fewshot_tune.jsonl"
    elif mode == "tune":  # validation pumps of P2-style LOPO folds, never test
        for fid in [0, 3, 5, 10]:
            for method in CONFIGS:
                for cfg in [dict(episodes=1500, lam=0.5, alpha=1.0), dict(episodes=1500, lam=0.1, alpha=5.0),
                            dict(episodes=1500, lam=0.1, alpha=1.0, normalize=True, scale=4.0),
                            dict(episodes=1500, lam=0.5, alpha=4.0, normalize=True, scale=4.0)]:
                    jobs.append(dict(setting="FS1", fold=fid, method=method, seed=0, cfg=cfg, eval_on="val"))
        out = ROOT / "results" / "fewshot_tune.jsonl"
    else:
        best = json.load(open(ROOT / "results" / "fewshot_frozen.json"))
        for setting, folds in [("FS1", range(11)), ("FS2", range(11)), ("FS3", [4, 9])]:
            for fid in folds:
                for seed in [0, 1, 2]:
                    for method in list(CONFIGS) + ["LightGBM (A+H)"]:
                        jobs.append(dict(setting=setting, fold=fid, method=method, seed=seed,
                                         cfg=best.get(method, {})))
        out = ROOT / "results" / "raw_fewshot.jsonl"
    if out.exists() and mode != "tune2":
        out.unlink()
    print(mode, len(jobs), flush=True)
    run(jobs, out, n)
    print("done", flush=True)
