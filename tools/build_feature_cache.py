"""Build data/feature_cache.npz from the raw ESPset files (run once after downloading ESPset).

    python tools/build_feature_cache.py <ESPset folder>      # folder with features.csv and spectrum.csv

Writes A (7 given features), H (harmonic features), B (0.05X bins), F (0.01X fine bins, 0-4X), y, esp.
spectrum.csv (6,032 x 12,103) is converted once to spectrum_f16.npy next to it to save memory.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from espcl import features as Fe  # noqa: E402


def main(d):
    d = Path(d)
    if not any((d / n).exists() for n in ["spectrum.npy", "spectrum_f16.npy"]):
        print("converting spectrum.csv -> spectrum_f16.npy (one time, a few minutes)")
        first = open(d / "spectrum.csv").readline()
        sep = ";" if first.count(";") > first.count(",") else ","
        hdr = 0 if any(c.isalpha() for c in first.split(sep)[0]) else None
        S = pd.read_csv(d / "spectrum.csv", sep=sep, header=hdr).to_numpy(np.float32)
        if S.shape[1] > 12103:  # leading id column(s)
            S = S[:, -12103:]
        np.save(d / "spectrum_f16.npy", S.astype(np.float16))
    df, y, esp = Fe.load_features(d)
    A, an = Fe.given_features(df)
    S = Fe.load_spectrum(d)
    H, hn = Fe.harmonic_features(S)
    B, bn = Fe.binned_spectrum(S)
    F, fn = Fe.binned_spectrum(S, width=0.01)
    out = ROOT / "data" / "feature_cache.npz"; out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, A=A, H=H, B=B, F=F.astype(np.float32), y=y, esp=esp, A_names=np.array(an),
                        H_names=np.array(hn), B_names=np.array(bn), F_names=np.array(fn))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
