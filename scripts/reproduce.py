"""One command to rebuild the integrated benchmark from ESPset.

    python scripts/reproduce.py --data path/to/ESPset --quick   # ~2 min: checks the environment against the paper tables
    python scripts/reproduce.py --data path/to/ESPset           # full pipeline: runs, tables, figures, models, website data

The folder given to --data must contain ESPset's features.csv and spectrum.csv. Hyperparameters are
read from results/frozen_config.json and results/fewshot_frozen.json, which were selected on validation
pumps only (scripts/tune.py and `run_fewshot.py tune` regenerate the validation scores).
Seeds: continual-learning main grid 0, 1, 2; few-shot test 0, 1, 2; ablations, deployment profile and t-SNE 0.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "data" / "feature_cache.npz"
BLOCKS = ["main", "p2r", "p5", "p7", "buffer", "imbalance", "features", "plastic"]


def step(title, args):
    print(f"\n== {title}", flush=True)
    t = time.time()
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    print(f"   done in {time.time() - t:.0f} s", flush=True)


def quick(n_jobs):
    """Re-run SLDA (deterministic) and iCaRL on P3, seed 0, and compare with results/tables/leaderboard_P3.csv."""
    import numpy as np
    import pandas as pd
    from joblib import Parallel, delayed
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_main
    from espcl import runner
    from espcl.metrics import classification_metrics

    board = pd.read_csv(ROOT / "results" / "tables" / "leaderboard_P3.csv")
    ok = True
    for method in ["SLDA", "iCaRL"]:
        jobs = [j for j in run_main.block("main") if j["method"] == method and j["protocol"] == "P3" and j["seed"] == 0]
        res = Parallel(n_jobs=n_jobs)(delayed(runner._job)(j) for j in jobs)
        yt = np.concatenate([r["y_true"] for r in res]); yp = np.concatenate([r["y_pred"] for r in res])
        f1 = classification_metrics(yt, yp)["macro_f1"]
        ref = board.loc[board.method == method, "Macro-F1"].iloc[0]
        print(f"{method:6s} P3 seed 0, {len(jobs)} folds pooled: macro-F1 {f1:.3f}   (table, 3 seeds: {ref})")
        if method == "SLDA":
            ok &= abs(f1 - float(str(ref).split()[0])) < 1e-3
    print("environment reproduces the tables" if ok else "MISMATCH: check package versions against requirements.txt")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="ESPset folder with features.csv and spectrum.csv (needed once, to build the feature cache)")
    ap.add_argument("--quick", action="store_true", help="only verify the environment (about 2 minutes on 4 cores)")
    ap.add_argument("--jobs", type=int, default=4, help="parallel workers")
    a = ap.parse_args()

    if not CACHE.exists():
        if not a.data:
            sys.exit("data/feature_cache.npz not found: pass --data path/to/ESPset")
        step("feature cache", ["tools/build_feature_cache.py", a.data])
    if a.quick:
        sys.exit(0 if quick(a.jobs) else 1)

    for b in BLOCKS:
        step(f"continual-learning benchmark: {b}", ["scripts/run_main.py", b, str(a.jobs)])
    step("tables and figures", ["scripts/analyze.py"])
    step("few-shot meta-learning (FS1-FS3)", ["scripts/run_fewshot.py", "test", str(a.jobs)])
    step("deployment profile and ONNX registry", ["scripts/mlops_benchmark.py"])
    step("t-SNE maps", ["scripts/tsne_maps.py"])
    step("website data", ["scripts/export_web_data.py", "docs/data.js"])
    print("\nAll results are in results/ and docs/data.js. Latency: start the service, then run scripts/e2e_latency.py.")


if __name__ == "__main__":
    main()
