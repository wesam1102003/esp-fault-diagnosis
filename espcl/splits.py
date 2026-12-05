"""Split protocols P1-P7 (+ proposed P2R, P8) for ESPset.

Every fold is a dict with integer index arrays: train, val, test (and optional calib for P7),
plus the pump lists. Pumps are the grouping unit: in every protocol except P1, a pump that
appears in test never appears in train or val.

P1  Stratified random 5-fold              leakage-prone upper-bound reference only
P2  Stratified group K-fold by pump       PRIMARY benchmark, 4 fixed pump groups (team design),
                                          pumps 4 and 9 (the only Misalignment pumps) in separate
                                          test folds so two folds contain Misalignment
P2R Repeated constrained group K-fold     (proposed) many random pump partitions satisfying the
                                          same constraint -> variance across partitions
P3  Leave-one-pump-out (LOPO)             11 folds; absent-class recall = NaN (masked)
P4  Leave-K-pumps-out repeated            K=3, repeats drawn so every test set contains >=1
                                          Misalignment pump and >=3 classes ("minority-guaranteed")
P5  Low-data fractions                    P2 folds, training pumps subsampled 10/25/50 %
                                          stratified per (pump, class) with >=1 sample kept
P6  Temporal                              DROPPED: ESPset has no timestamps (lag-1 autocorr ~0)
P7  Per-pump few-shot calibration         LOPO; K labelled samples per class of the target pump
                                          form a calibration set, the rest of that pump is test
P8  Leave-one-Misalignment-pump-out       (proposed) the two folds of P3 that test pumps 4 / 9,
                                          i.e. does Misalignment generalise across pumps at all?
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

MIS = 4  # Misalignment class id


def _idx(esp, pumps):
    return np.where(np.isin(esp, pumps))[0]


def _fold(name, fid, train_p, val_p, test_p, esp, **extra):
    f = {
        "protocol": name, "fold": fid,
        "train_pumps": sorted(map(int, train_p)), "val_pumps": sorted(map(int, val_p)),
        "test_pumps": sorted(map(int, test_p)),
        "train": _idx(esp, train_p), "val": _idx(esp, val_p), "test": _idx(esp, test_p),
    }
    f.update(extra)
    return f


def choose_val_pump(train_val_pumps, y, esp, seed):
    """Validation pump: the non-Misalignment pump whose class set is largest (ties -> seeded)."""
    rng = np.random.RandomState(seed)
    cands = [p for p in train_val_pumps if not np.any((esp == p) & (y == MIS))]
    if not cands:
        cands = list(train_val_pumps)
    ncls = np.array([len(np.unique(y[esp == p])) for p in cands])
    best = [p for p, n in zip(cands, ncls) if n == ncls.max()]
    return [best[rng.randint(len(best))]]


# ---------------------------------------------------------------- P1
def p1(y, esp, seed=0, k=5):
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    folds = []
    for i, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        # inner stratified 10% validation from training rows (also leaky, by design)
        rng = np.random.RandomState(seed + i)
        val = []
        for c in np.unique(y[tr]):
            ci = tr[y[tr] == c]
            val.extend(rng.choice(ci, max(1, len(ci) // 10), replace=False))
        val = np.array(sorted(val))
        tr = np.setdiff1d(tr, val)
        folds.append({"protocol": "P1", "fold": i, "train": tr, "val": val, "test": te,
                      "train_pumps": "mixed", "val_pumps": "mixed", "test_pumps": "mixed"})
    return folds


# ---------------------------------------------------------------- P2
P2_GROUPS = [[0, 4], [6, 8, 9], [3, 5], [1, 2, 7, 10]]  # team's fixed partition (kept for continuity)


def p2(y, esp, seed=0, groups=P2_GROUPS, name="P2"):
    pumps = sorted(np.unique(esp))
    folds = []
    for i, test_p in enumerate(groups):
        rest = [p for p in pumps if p not in test_p]
        val_p = choose_val_pump(rest, y, esp, seed + i)
        train_p = [p for p in rest if p not in val_p]
        folds.append(_fold(name, i, train_p, val_p, test_p, esp))
    return folds


def p2r(y, esp, n_repeats=5, k=4, seed=0):
    """Proposed: repeated constrained group K-fold. Each repeat draws a random partition of the
    11 pumps into k groups with sizes as equal as possible, pumps 4 and 9 in different groups."""
    rng = np.random.RandomState(seed)
    pumps = np.array(sorted(np.unique(esp)))
    mis_p = sorted(np.unique(esp[y == MIS]))
    out, seen = [], set()
    while len(seen) < n_repeats:
        perm = rng.permutation(pumps)
        groups = [sorted(perm[j::k].tolist()) for j in range(k)]
        if len(mis_p) > 1 and any(all(m in g for m in mis_p) for g in groups):
            continue
        key = tuple(tuple(g) for g in sorted(groups))
        if key in seen:
            continue
        seen.add(key)
        r = len(seen) - 1
        for f in p2(y, esp, seed=seed + 100 * r, groups=groups, name="P2R"):
            f["repeat"] = r
            f["fold"] = r * k + f["fold"]
            out.append(f)
    return out


# ---------------------------------------------------------------- P3 / P8
def p3(y, esp, seed=0):
    pumps = sorted(np.unique(esp))
    folds = []
    for i, p in enumerate(pumps):
        rest = [q for q in pumps if q != p]
        val_p = choose_val_pump(rest, y, esp, seed + i)
        train_p = [q for q in rest if q not in val_p]
        folds.append(_fold("P3", i, train_p, val_p, [p], esp))
    return folds


def p8(y, esp, seed=0):
    mis_p = set(np.unique(esp[y == MIS]).tolist())
    out = []
    for f in p3(y, esp, seed):
        if f["test_pumps"][0] in mis_p:
            f = dict(f, protocol="P8")
            out.append(f)
    return out


# ---------------------------------------------------------------- P4
def p4(y, esp, k_out=3, n_repeats=10, seed=0, min_classes=3):
    rng = np.random.RandomState(seed)
    pumps = np.array(sorted(np.unique(esp)))
    mis_p = set(np.unique(esp[y == MIS]).tolist())
    folds, seen = [], set()
    tries = 0
    while len(folds) < n_repeats and tries < 10000:
        tries += 1
        test_p = sorted(rng.choice(pumps, k_out, replace=False).tolist())
        if tuple(test_p) in seen:
            continue
        rest = [p for p in pumps if p not in test_p]
        has_mis_test = any(p in mis_p for p in test_p)
        has_mis_train = any(p in mis_p for p in rest)
        ncls = len(np.unique(y[np.isin(esp, test_p)]))
        if not (has_mis_test and has_mis_train and ncls >= min_classes):
            continue
        seen.add(tuple(test_p))
        val_p = choose_val_pump(rest, y, esp, seed + len(folds))
        train_p = [p for p in rest if p not in val_p]
        folds.append(_fold("P4", len(folds), train_p, val_p, test_p, esp))
    return folds


# ---------------------------------------------------------------- P5
def p5(y, esp, frac, seed=0):
    out = []
    for f in p2(y, esp, seed):
        rng = np.random.RandomState(seed + 1000 * f["fold"] + int(frac * 100))
        keep = []
        tr = f["train"]
        for p in np.unique(esp[tr]):
            for c in np.unique(y[tr]):
                ci = tr[(esp[tr] == p) & (y[tr] == c)]
                if len(ci) == 0:
                    continue
                n = max(1, int(round(frac * len(ci))))
                keep.extend(rng.choice(ci, n, replace=False))
        f = dict(f, protocol=f"P5_{int(frac * 100)}", train=np.array(sorted(keep)), fraction=frac)
        out.append(f)
    return out


# ---------------------------------------------------------------- P7
def p7(y, esp, shots=5, seed=0):
    """LOPO + K labelled calibration samples per class from the target pump.
    A class with <= 2*shots samples on the target pump gives at most half of them to calibration,
    so every present class keeps test samples."""
    out = []
    for f in p3(y, esp, seed):
        rng = np.random.RandomState(seed + f["fold"])
        te = f["test"]
        calib, test = [], []
        for c in np.unique(y[te]):
            ci = rng.permutation(te[y[te] == c])
            n = min(shots, len(ci) // 2)
            calib.extend(ci[:n])
            test.extend(ci[n:])
        out.append(dict(f, protocol=f"P7_{shots}shot", calib=np.array(sorted(calib), dtype=int),
                        test=np.array(sorted(test), dtype=int), shots=shots))
    return out


def all_protocols(y, esp, seed=0):
    return {
        "P1": p1(y, esp, seed),
        "P2": p2(y, esp, seed),
        "P2R": p2r(y, esp, seed=seed),
        "P3": p3(y, esp, seed),
        "P4": p4(y, esp, seed=seed),
        "P5_10": p5(y, esp, 0.10, seed),
        "P5_25": p5(y, esp, 0.25, seed),
        "P5_50": p5(y, esp, 0.50, seed),
        "P7_5shot": p7(y, esp, 5, seed),
        "P8": p8(y, esp, seed),
    }


def check_no_leakage(fold, esp):
    if fold["protocol"] == "P1":
        return True
    tr = set(esp[fold["train"]]) | set(esp[fold["val"]])
    te = set(esp[fold["test"]])
    assert not (tr & te), f"pump leakage in {fold['protocol']} fold {fold['fold']}: {tr & te}"
    assert not (set(fold["train"]) & set(fold["test"]))
    if "calib" in fold:
        assert not (set(fold["calib"]) & set(fold["test"]))
    return True
