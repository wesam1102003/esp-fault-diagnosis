"""Data loading and physics-informed feature engineering for ESPset.

Spectrum: 12,103 order-normalised bins, bin 3003 = 1X (running speed), 6006 = 2X, 9009 = 3X,
12012 = 4X. Resolution = 1/3003 of the running frequency.

Feature sets
  A    : the 7 features shipped with ESPset (log-transformed where strictly positive)
  H    : harmonic / band features computed from the spectrum (this work)
  A+H  : both (default)
  BINS : 0-4X log spectrum max-pooled into 0.05X bins (80 values), for an ablation
All features are computed per sample from that sample alone (no dataset statistics), so the
feature step carries no information across splits. Scaling is fitted on training rows only (see pipeline).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CLASS_NAMES = ["Normal", "Unbalance", "Faulty sensor", "Rubbing", "Misalignment"]

ONE_X = 3003
GIVEN = ["median(8,13)", "rms(98,102)", "median(98,102)", "peak1x", "peak2x", "a", "b"]
EPS = 1e-9


def load_features(data_dir):
    df = pd.read_csv(Path(data_dir) / "features.csv", sep=";")
    lab = {n: i for i, n in enumerate(CLASS_NAMES)}
    y = df["label"].map(lab)
    if y.isna().any():
        raise ValueError(f"unknown labels: {df.loc[y.isna(), 'label'].unique()}")
    return df, y.to_numpy(int), df["esp_id"].to_numpy(int)


def load_spectrum(data_dir):
    d = Path(data_dir)
    for name in ["spectrum.npy", "spectrum_f16.npy"]:
        if (d / name).exists():
            return np.load(d / name, mmap_mode="r")
    parts = sorted(d.glob("spectrum_f32_part*.npy"))
    if parts:
        return np.concatenate([np.load(p) for p in parts])
    raise FileNotFoundError("no spectrum file found in " + str(d))


def given_features(df):
    X = df[GIVEN].to_numpy(float)
    out, names = [], []
    for j, n in enumerate(GIVEN):
        col = X[:, j]
        if np.all(col > 0):
            out.append(np.log10(col + EPS)); names.append(f"log_{n}")
        else:
            out.append(col); names.append(n)
    return np.column_stack(out), names


def _band(S, lo, hi):
    a, b = int(round(lo * ONE_X)), int(round(hi * ONE_X)) + 1
    a, b = max(a, 1), min(b, S.shape[1])
    return np.asarray(S[:, a:b], dtype=np.float64)


def harmonic_features(S, chunk=512):
    """Physics-informed features. Orders: 0.5X..4X peaks (+-2 %), band RMS, noise floors,
    harmonic ratios, sub-synchronous energy, spectral shape statistics."""
    rows = []
    names = None
    for s in range(0, S.shape[0], chunk):
        blk = np.asarray(S[s:s + chunk], dtype=np.float64)
        blk = np.abs(blk)
        feats = {}
        for o in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
            w = 0.02 * (1 if o >= 1 else 0.5)
            band = _band(blk, o - w, o + w)
            if band.shape[1] == 0:
                continue
            tag = f"{o:g}x"
            feats[f"lpeak_{tag}"] = np.log10(band.max(1) + EPS)
            feats[f"lrms_{tag}"] = np.log10(np.sqrt((band ** 2).mean(1)) + EPS)
        # noise floors (medians) between harmonics
        for lo, hi in [(0.02, 0.08), (0.08, 0.13), (0.13, 0.4), (0.6, 0.9), (1.1, 1.4), (1.6, 1.9),
                       (2.1, 2.9), (3.1, 3.9)]:
            feats[f"lfloor_{lo:g}_{hi:g}"] = np.log10(np.median(_band(blk, lo, hi), 1) + EPS)
        p1 = feats["lpeak_1x"]
        for o in ["0.5x", "1.5x", "2x", "2.5x", "3x", "4x"]:
            if f"lpeak_{o}" in feats:
                feats[f"ratio_{o}_1x"] = feats[f"lpeak_{o}"] - p1
        feats["snr_1x"] = p1 - feats["lfloor_0.6_0.9"]
        feats["snr_2x"] = feats["lpeak_2x"] - feats["lfloor_1.6_1.9"]
        full = _band(blk, 0.01, 4.0)
        feats["lrms_total"] = np.log10(np.sqrt((full ** 2).mean(1)) + EPS)
        sub = _band(blk, 0.01, 0.4)
        feats["lrms_subsync"] = np.log10(np.sqrt((sub ** 2).mean(1)) + EPS)
        # share of energy at harmonics vs broadband
        e_tot = (full ** 2).sum(1) + EPS
        e_h = sum((_band(blk, o - 0.02, o + 0.02) ** 2).sum(1) for o in [1, 2, 3, 4])
        feats["harmonic_energy_share"] = e_h / e_tot
        # spectral centroid / spread (orders) and entropy
        f = np.arange(full.shape[1]) / ONE_X + 0.01
        pw = full ** 2 / e_tot[:, None]
        cen = (pw * f).sum(1)
        feats["centroid_order"] = cen
        feats["spread_order"] = np.sqrt((pw * (f - cen[:, None]) ** 2).sum(1))
        feats["spectral_entropy"] = -(pw * np.log(pw + 1e-20)).sum(1) / np.log(full.shape[1])
        # kurtosis of log spectrum (peakiness)
        ls = np.log10(full + EPS)
        z = (ls - ls.mean(1, keepdims=True)) / (ls.std(1, keepdims=True) + EPS)
        feats["logspec_kurtosis"] = (z ** 4).mean(1)
        feats["logspec_skew"] = (z ** 3).mean(1)
        if names is None:
            names = list(feats)
        rows.append(np.column_stack([feats[n] for n in names]))
    return np.vstack(rows), names


def binned_spectrum(S, width=0.05, max_order=4.0, chunk=512):
    edges = np.round(np.arange(0, max_order + 1e-9, width) * ONE_X).astype(int)
    edges[0] = 1
    out = []
    for s in range(0, S.shape[0], chunk):
        blk = np.abs(np.asarray(S[s:s + chunk], dtype=np.float64))
        out.append(np.column_stack([np.log10(blk[:, a:b].max(1) + EPS) for a, b in zip(edges[:-1], edges[1:])]))
    names = [f"bin_{edges[i] / ONE_X:.2f}" for i in range(len(edges) - 1)]
    return np.vstack(out), names


def build_feature_cache(data_dir, out_path):
    df, y, esp = load_features(data_dir)
    A, an = given_features(df)
    S = load_spectrum(data_dir)
    assert S.shape[0] == len(df), (S.shape, len(df))
    H, hn = harmonic_features(S)
    B, bn = binned_spectrum(S)
    np.savez_compressed(out_path, A=A, H=H, B=B, y=y, esp=esp,
                        A_names=np.array(an), H_names=np.array(hn), B_names=np.array(bn))
    return out_path


def load_cache(path, feature_set="A+H"):
    z = np.load(path, allow_pickle=False)
    parts = {"A": (z["A"], list(z["A_names"])), "H": (z["H"], list(z["H_names"])),
             "B": (z["B"], list(z["B_names"]))}
    keys = {"A": ["A"], "H": ["H"], "A+H": ["A", "H"], "BINS": ["B"], "A+H+BINS": ["A", "H", "B"]}[feature_set]
    X = np.hstack([parts[k][0] for k in keys]).astype(np.float32)
    names = sum([parts[k][1] for k in keys], [])
    return X, z["y"].astype(int), z["esp"].astype(int), names


def fine_bins(S, width=0.01, max_order=4.0, chunk=512):
    return binned_spectrum(S, width, max_order, chunk)


if __name__ == "__main__":
    import sys, time
    d = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
    t = time.time()
    S = np.load(d / "spectrum_f16.npy", mmap_mode="r")
    print("spectrum", S.shape, S.dtype, flush=True)
    H, hn = harmonic_features(S)
    print("H", H.shape, time.time() - t, flush=True)
    B, bn = binned_spectrum(S)
    print("B", B.shape, time.time() - t, flush=True)
    np.savez_compressed(out / "feat_HB.npz", H=H.astype(np.float32), B=B.astype(np.float32),
                        H_names=np.array(hn), B_names=np.array(bn))
    F1, fn = fine_bins(S)
    print("F", F1.shape, time.time() - t, flush=True)
    np.savez_compressed(out / "feat_fine_bins.npz", F=F1.astype(np.float16), F_names=np.array(fn))
    for p in sorted(out.glob("*.npz")):
        print(p.name, p.stat().st_size)
