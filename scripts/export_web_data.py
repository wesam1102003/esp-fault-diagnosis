"""Export everything the website shows into website/data.js (window.ESP_DATA = {...}).
Every number on the site comes from results/ files written by the experiment scripts."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from espcl import features, runner, splits  # noqa: E402
from espcl.metrics import CLASS_NAMES, classification_metrics  # noqa: E402

CACHE = ROOT / "data" / "feature_cache.npz"
RES = ROOT / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "website" / "data.js"
r3 = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)


def pooled(df, group):
    agg, _ = runner.pooled(df, group=group)
    return agg


def main():
    D = {}
    X, y, esp, _ = features.load_cache(CACHE, "FINE")
    D["classes"] = CLASS_NAMES
    ct = np.zeros((11, 5), int)
    np.add.at(ct, (esp, y), 1)
    D["counts"] = ct.tolist()
    D["meanSpectra"] = [X[y == c].mean(0)[::2].round(3).tolist() for c in range(5)]  # 200 pts, 0-4X

    main_df = runner.load_results(RES / "raw_main.jsonl")
    agg = pooled(main_df, ["protocol", "method"])
    keys = ["accuracy", "macro_f1", "balanced_accuracy", "normal_fpr", "recall_rubbing", "recall_misalignment", "bwt", "forgetting"]
    D["leaderboard"] = {p: [{"method": r.method, **{k: r3(getattr(r, f"{k}_mean")) for k in keys},
                             "f1_std": r3(r.macro_f1_std)} for r in agg[agg.protocol == p].itertuples()]
                        for p in ["P1", "P2", "P3", "P4"]}
    # R matrices
    D["rmatrix"] = {}
    for m in ["Finetune", "ER", "iCaRL", "Replay-LGBM", "SLDA", "GDumb"]:
        d = main_df[(main_df.protocol == "P3") & (main_df.method == m)]
        D["rmatrix"][m] = np.round(np.nanmean(np.array(d.R.to_list(), float), 0), 3).tolist()
    # per pump (P3)
    pp = pd.read_csv(RES / "tables" / "lopo_per_pump.csv")
    D["perPump"] = {m: g.sort_values("pump")[["pump", "accuracy", "macro_f1", "recall_misalignment"]].round(3)
                    .replace({np.nan: None}).to_dict("records") for m, g in pp.groupby("method")}
    # splits
    P = splits.all_protocols(y, esp)
    D["splits"] = {k: [{"train": f["train_pumps"], "val": f["val_pumps"], "test": f["test_pumps"]} for f in P[k]]
                   for k in ["P2", "P3", "P4", "P2R"]}
    # other blocks
    for name, f in [("p2r", "p2r_partition_spread.csv"), ("p5", "p5_lowdata_macro_f1.csv"),
                    ("buffer", "buffer_sweep_macro_f1.csv")]:
        D[name] = pd.read_csv(RES / "tables" / f).replace({np.nan: None}).round(3).to_dict("records")
    p7 = runner.load_results(RES / "raw_p7.jsonl")
    a7 = pooled(p7, ["method", "p7_mode"])
    D["p7"] = [{"method": r.method, "mode": r.p7_mode, "macro_f1": r3(r.macro_f1_mean), "accuracy": r3(r.accuracy_mean),
                "mis": r3(r.recall_misalignment_mean)} for r in a7.itertuples()]
    imb = pd.read_csv(RES / "tables" / "imbalance_ablation.csv")
    D["imbalance"] = imb[["tag", "method", "macro_f1_mean", "recall_misalignment_mean"]].round(3).to_dict("records")
    if (RES / "raw_fewshot.jsonl").exists():
        fs = pd.read_json(RES / "raw_fewshot.jsonl", lines=True)
        rows = []
        for (s, m), g in fs.groupby(["setting", "method"]):
            per_seed = []
            for sd, gg in g.groupby("seed"):
                q = classification_metrics(np.concatenate(gg.y_true.to_list()), np.concatenate(gg.y_pred.to_list()))
                per_seed.append([q["accuracy"], q["macro_f1"], q["balanced_accuracy"], q["recall_misalignment"]])
            a = np.nanmean(np.array(per_seed, float), 0); sdv = np.nanstd(np.array(per_seed, float), 0)
            rows.append({"setting": s, "method": m, "accuracy": r3(a[0]), "macro_f1": r3(a[1]), "f1_std": r3(sdv[1]),
                         "balanced_accuracy": r3(a[2]), "mis": r3(a[3])})
        D["fewshot"] = rows
    if (RES / "tables" / "mlops_benchmark.csv").exists():
        D["mlops"] = pd.read_csv(RES / "tables" / "mlops_benchmark.csv").replace({np.nan: None}).round(4).to_dict("records")
    if (RES / "tsne.json").exists():
        D["tsne"] = json.load(open(RES / "tsne.json"))
    # live replay stream: real LOPO predictions (seed 0) of two models per held-out pump
    Xs, _, _, _ = features.load_cache(CACHE, "FINE")
    Ah, _, _, hn = features.load_cache(CACHE, "A+H")
    i1, i2 = hn.index("lpeak_1x"), hn.index("lpeak_2x")
    stream = {}
    pred = {}
    for m in ["Joint-LGBM", "iCaRL", "SLDA"]:
        d = main_df[(main_df.protocol == "P3") & (main_df.method == m) & (main_df.seed == 0)]
        pr = np.full(len(y), -1)
        for r in d.itertuples():
            pr[np.array(r.test_idx)] = r.y_pred
        pred[m] = pr
    rng = np.random.RandomState(0)
    for p in range(11):
        rows = np.where(esp == p)[0]
        # keep every fault sample + a sample of Normal, then a seeded random order (no timestamps exist)
        fault = rows[y[rows] != 0]; norm = rows[y[rows] == 0]
        keep = np.concatenate([fault[:90], rng.choice(norm, min(len(norm), 110), replace=False)])
        keep = rng.permutation(keep)
        stream[p] = [{"r": int(r), "t": int(y[r]), "lgbm": int(pred["Joint-LGBM"][r]), "icarl": int(pred["iCaRL"][r]),
                      "slda": int(pred["SLDA"][r]), "p1": round(float(Ah[r, i1]), 3), "p2": round(float(Ah[r, i2]), 3),
                      "s": Xs[r, ::5].round(2).tolist()} for r in keep]
    D["stream"] = stream
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o
    D = clean(D)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.ESP_DATA = " + json.dumps(D, separators=(",", ":"), allow_nan=False, default=lambda o: None) + ";\n")
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
