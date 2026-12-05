"""Aggregate raw results into tables (CSV + Markdown) and figures (PNG, 200 dpi)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from espcl import runner  # noqa: E402
from espcl.metrics import classification_metrics, CLASS_NAMES  # noqa: E402

RES = ROOT / "results"
TAB = RES / "tables"; TAB.mkdir(exist_ok=True)
FIG = RES / "figures"; FIG.mkdir(exist_ok=True)

FAMILY = {
    "Joint": "Bound", "Cumulative": "Bound", "Finetune": "Bound", "Joint-LGBM": "Classical ref.",
    "ER": "Replay", "ER-CB": "Replay", "ER-ACE": "Replay", "ER-ACE-CB": "Replay", "ER-CB-BFT": "Replay",
    "DER++": "Replay", "GDumb": "Replay", "iCaRL": "Replay + prototypes",
    "LwF": "Regularisation", "EWC": "Regularisation",
    "SLDA": "Prototype (no memory)", "Replay-LGBM": "Replay + trees (proposed)",
}
FAM_COLOR = {"Bound": "#8c8c8c", "Classical ref.": "#00b894", "Replay": "#257de0",
             "Replay + prototypes": "#6a4ce2", "Regularisation": "#f47230",
             "Prototype (no memory)": "#ee7fac", "Replay + trees (proposed)": "#008a17"}
ORDER = ["Joint-LGBM", "Joint", "Cumulative", "Replay-LGBM", "iCaRL", "ER-CB-BFT", "GDumb", "SLDA",
         "ER-ACE", "ER-ACE-CB", "ER", "ER-CB", "DER++", "LwF", "EWC", "Finetune"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.dpi": 200, "savefig.bbox": "tight"})

SHOW = {"accuracy": "Acc", "macro_f1": "Macro-F1", "balanced_accuracy": "Bal.Acc", "normal_fpr": "Normal FPR",
        "recall_rubbing": "Rec Rubbing", "recall_misalignment": "Rec Misalign", "bwt": "BWT",
        "forgetting": "Forgetting", "time_s": "Time/run (s)"}


def load(name):
    p = RES / f"raw_{name}.jsonl"
    return runner.load_results(p) if p.exists() else None


def fmt(m, s, nd=3):
    if pd.isna(m):
        return "n/a"
    return f"{m:.{nd}f} ± {s:.{nd}f}" if not pd.isna(s) else f"{m:.{nd}f}"


def leaderboard(df, group=("protocol", "method")):
    agg, seeds = runner.pooled(df, group=list(group))
    return agg, seeds


def md_table(agg, cols, index_cols, path, sort=None):
    rows = []
    for _, r in agg.iterrows():
        row = {c: r[c] for c in index_cols}
        for c in cols:
            row[SHOW.get(c, c)] = fmt(r.get(f"{c}_mean"), r.get(f"{c}_std"), 2 if c == "time_s" else 3)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".md").write_text(t.to_markdown(index=False))
    return t


def sort_methods(agg):
    agg = agg.copy()
    agg["_o"] = agg["method"].map({m: i for i, m in enumerate(ORDER)})
    return agg.sort_values("_o").drop(columns="_o")


MAIN_COLS = ["accuracy", "macro_f1", "balanced_accuracy", "normal_fpr", "recall_rubbing",
             "recall_misalignment", "bwt", "forgetting", "time_s"]


def main_tables(df):
    out = {}
    agg, seeds = leaderboard(df)
    for p in sorted(agg.protocol.unique()):
        a = sort_methods(agg[agg.protocol == p])
        a.insert(2, "family", a.method.map(FAMILY))
        out[p] = md_table(a, MAIN_COLS, ["method", "family"], TAB / f"leaderboard_{p}")
    agg.to_csv(TAB / "all_main_pooled.csv", index=False)
    return agg, seeds


def per_fold_table(df, protocol):
    a = runner.per_fold(df[df.protocol == protocol], group=["protocol", "method"])
    a = sort_methods(a)
    cols = ["accuracy", "macro_f1", "balanced_accuracy", "recall_misalignment", "recall_rubbing"]
    rows = []
    for _, r in a.iterrows():
        row = {"method": r.method}
        for c in cols:
            row[SHOW[c]] = fmt(r[f"{c}_mean"], r[f"{c}_std"]) + f" (n={int(r[f'{c}_count'])})"
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / f"perfold_{protocol}.csv", index=False)
    (TAB / f"perfold_{protocol}.md").write_text(t.to_markdown(index=False))


def lopo_pump_table(df, methods):
    d = df[(df.protocol == "P3") & (df.method.isin(methods))]
    rows = []
    for (m, tp), g in d.groupby(["method", "test_pumps"]):
        rows.append({"method": m, "pump": int(json.loads(tp)[0]),
                     **{k: float(np.nanmean(g[k].astype(float))) for k in
                        ["accuracy", "macro_f1", "recall_unbalance", "recall_faulty_sensor", "recall_rubbing",
                         "recall_misalignment", "normal_fpr"]}})
    t = pd.DataFrame(rows).sort_values(["method", "pump"])
    t.to_csv(TAB / "lopo_per_pump.csv", index=False)
    # markdown keeps NaN visible as 'NaN (absent)'
    tm = t.copy()
    for c in tm.columns[2:]:
        tm[c] = tm[c].map(lambda v: "NaN (absent)" if pd.isna(v) else f"{v:.3f}")
    (TAB / "lopo_per_pump.md").write_text(tm.to_markdown(index=False))
    return t


def fig_leakage(agg):
    ms = [m for m in ["Joint-LGBM", "Joint", "Replay-LGBM", "iCaRL", "ER-CB-BFT", "GDumb", "SLDA", "ER", "Finetune"]
          if m in set(agg.method)]
    prots = [p for p in ["P1", "P2", "P3", "P4"] if p in set(agg.protocol)]
    colors = {"P1": "#ec4647", "P2": "#257de0", "P3": "#6a4ce2", "P4": "#00b894"}
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(prots)
    x = np.arange(len(ms))
    for i, p in enumerate(prots):
        a = agg[agg.protocol == p].set_index("method").reindex(ms)
        ax.bar(x + i * w - 0.4 + w / 2, a["macro_f1_mean"], w * 0.92, yerr=a["macro_f1_std"],
               color=colors[p], label={"P1": "P1 random 5-fold (leaky)", "P2": "P2 group k-fold",
                                       "P3": "P3 LOPO", "P4": "P4 leave-3-out"}[p], capsize=2,
               error_kw={"lw": 0.8})
    ax.set_xticks(x); ax.set_xticklabels(ms, rotation=20)
    ax.set_ylabel("Macro-F1 (pooled over folds)"); ax.set_ylim(0, 1)
    ax.legend(ncol=4, loc="upper right", frameon=False, fontsize=8)
    ax.set_title("Random splits overstate every method: the pump leak")
    fig.savefig(FIG / "fig_leakage_gap.png"); plt.close(fig)


def fig_main_bar(agg, protocol="P2"):
    a = sort_methods(agg[agg.protocol == protocol]).iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    y = np.arange(len(a))
    cols = a.method.map(FAMILY).map(FAM_COLOR)
    ax[0].barh(y, a["macro_f1_mean"], xerr=a["macro_f1_std"], color=cols, height=0.7, capsize=2)
    ax[0].set_yticks(y); ax[0].set_yticklabels(a.method)
    ax[0].set_xlabel("Macro-F1"); ax[0].set_xlim(0, 1)
    ax[1].barh(y - 0.18, a["recall_misalignment_mean"], 0.36, color="#ec4647", label="Misalignment recall")
    ax[1].barh(y + 0.18, a["recall_rubbing_mean"], 0.36, color="#00b894", label="Rubbing recall")
    ax[1].set_xlim(0, 1); ax[1].set_xlabel("Recall"); ax[1].legend(frameon=False, loc="lower right", fontsize=8)
    for m, c in FAM_COLOR.items():
        ax[0].barh([np.nan], [np.nan], color=c, label=m)
    ax[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle(f"{protocol}: final-stage results after the 3 continual stages (mean ± std over 3 seeds)")
    fig.savefig(FIG / f"fig_main_{protocol}.png"); plt.close(fig)


def fig_pareto(agg, protocol="P2"):
    a = agg[agg.protocol == protocol]
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for _, r in a.iterrows():
        c = FAM_COLOR[FAMILY[r.method]]
        ax.scatter(r.macro_f1_mean, r.recall_misalignment_mean, s=60, color=c, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(r.method, (r.macro_f1_mean, r.recall_misalignment_mean), fontsize=7, xytext=(4, 3),
                    textcoords="offset points")
    ax.set_xlabel("Macro-F1"); ax.set_ylabel("Misalignment recall"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.set_title(f"{protocol}: overall quality vs rarest-fault detection")
    fig.savefig(FIG / f"fig_pareto_{protocol}.png"); plt.close(fig)


def fig_rmatrix(df, protocol="P2", methods=("Finetune", "ER", "iCaRL", "Replay-LGBM")):
    fig, axs = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 3.2))
    for ax, m in zip(axs, methods):
        d = df[(df.protocol == protocol) & (df.method == m)]
        if d.empty:
            continue
        R = np.nanmean(np.array(d["R"].to_list(), float), axis=0)
        im = ax.imshow(R, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                if not np.isnan(R[i, j]):
                    ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center",
                            color="white" if R[i, j] > 0.6 else "#191919", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(["S0 N/U/S", "S1 Rub", "S2 Mis"], fontsize=7)
        ax.set_yticks(range(3)); ax.set_yticklabels(["after S0", "after S1", "after S2"], fontsize=7)
        ax.set_title(m, fontsize=9); ax.grid(False)
    fig.suptitle(f"R matrix ({protocol}): recall on each stage's classes after each stage")
    fig.savefig(FIG / f"fig_rmatrix_{protocol}.png"); plt.close(fig)


def fig_p2r(df):
    d = df[df.protocol == "P2R"].copy()
    if d.empty:
        return None
    d["repeat"] = d["fold"] // 4
    agg, _ = runner.pooled(d, group=["method", "repeat"])
    a = sort_methods(agg)
    ms = [m for m in ORDER if m in set(a.method)]
    fig, ax = plt.subplots(figsize=(10, 4))
    data = [a[a.method == m]["macro_f1_mean"].values for m in ms]
    ax.boxplot(data, tick_labels=ms, widths=0.5, medianprops={"color": "#191919"})
    for i, v in enumerate(data):
        ax.scatter(np.full(len(v), i + 1), v, s=14, color=FAM_COLOR[FAMILY[ms[i]]], zorder=3)
    ax.set_ylabel("Macro-F1 per random partition"); ax.set_ylim(0, 1)
    plt.setp(ax.get_xticklabels(), rotation=25)
    ax.set_title("P2R: 5 random constrained pump partitions - how much does the partition matter?")
    fig.savefig(FIG / "fig_p2r_spread.png"); plt.close(fig)
    t = a.groupby("method").agg(macro_f1_mean=("macro_f1_mean", "mean"), macro_f1_sd_partitions=("macro_f1_mean", "std"),
                                acc=("accuracy_mean", "mean"), mis=("recall_misalignment_mean", "mean")).round(3)
    t = t.reindex(ms)
    t.to_csv(TAB / "p2r_partition_spread.csv"); (TAB / "p2r_partition_spread.md").write_text(t.to_markdown())
    return t


def fig_p5(df, ref):
    d = pd.concat([df, ref[ref.protocol == "P2"]])
    agg, _ = runner.pooled(d, group=["protocol", "method"])
    frac = {"P5_10": 10, "P5_25": 25, "P5_50": 50, "P2": 100}
    agg["frac"] = agg.protocol.map(frac)
    ms = [m for m in ["Joint-LGBM", "Replay-LGBM", "iCaRL", "ER-CB-BFT", "GDumb", "SLDA", "ER", "Joint"] if m in set(agg.method)]
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for m in ms:
        a = agg[agg.method == m].sort_values("frac")
        ax.errorbar(a.frac, a.macro_f1_mean, yerr=a.macro_f1_std, marker="o", ms=5, lw=2, capsize=2,
                    color=FAM_COLOR[FAMILY[m]] if m not in ("ER", "GDumb", "Joint") else
                    {"ER": "#9cc3f0", "GDumb": "#1a4f8f", "Joint": "#5c5c5c"}[m], label=m)
    ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax.set_xlabel("Share of training-pump data kept"); ax.set_ylabel("Macro-F1 (P2 test pumps)"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=2); ax.set_title("P5 low-data fractions")
    fig.savefig(FIG / "fig_p5_lowdata.png"); plt.close(fig)
    t = agg.pivot_table(index="method", columns="frac", values="macro_f1_mean").round(3).reindex(
        [m for m in ORDER if m in set(agg.method)])
    t.to_csv(TAB / "p5_lowdata_macro_f1.csv"); (TAB / "p5_lowdata_macro_f1.md").write_text(t.to_markdown())
    return t


def fig_p7(df):
    agg, _ = runner.pooled(df, group=["method", "p7_mode"])
    ms = [m for m in ORDER if m in set(agg.method)]
    modes = ["none", "pbn", "pbn+fewshot"]
    lab = {"none": "no adaptation", "pbn": "pump-baseline normalisation (5 Normal shots)",
           "pbn+fewshot": "+ few-shot update (5 shots/class)"}
    col = {"none": "#8c8c8c", "pbn": "#257de0", "pbn+fewshot": "#008a17"}
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(ms)); w = 0.27
    for i, mo in enumerate(modes):
        a = agg[agg.p7_mode == mo].set_index("method").reindex(ms)
        ax.bar(x + (i - 1) * w, a.macro_f1_mean, w * 0.92, yerr=a.macro_f1_std, color=col[mo], label=lab[mo], capsize=2)
    ax.set_xticks(x); ax.set_xticklabels(ms, rotation=20); ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1 (LOPO, pooled)")
    ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.set_title("P7 per-pump few-shot calibration")
    fig.savefig(FIG / "fig_p7_calibration.png"); plt.close(fig)
    rows = []
    for m in ms:
        row = {"method": m}
        for mo in modes:
            r = agg[(agg.method == m) & (agg.p7_mode == mo)]
            if len(r):
                r = r.iloc[0]
                row[f"F1 {mo}"] = fmt(r.macro_f1_mean, r.macro_f1_std)
                row[f"Acc {mo}"] = fmt(r.accuracy_mean, r.accuracy_std)
                row[f"MisRec {mo}"] = f"{r.recall_misalignment_mean:.3f}"
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "p7_calibration.csv", index=False); (TAB / "p7_calibration.md").write_text(t.to_markdown(index=False))
    return agg


def ablation_table(df, name, key="tag"):
    agg, _ = runner.pooled(df, group=[key, "protocol", "method"])
    agg.to_csv(TAB / f"{name}.csv", index=False)
    t = agg.pivot_table(index=["protocol", "method"], columns=key, values="macro_f1_mean").round(3)
    (TAB / f"{name}_macro_f1.md").write_text(t.to_markdown())
    t2 = agg.pivot_table(index=["protocol", "method"], columns=key, values="recall_misalignment_mean").round(3)
    (TAB / f"{name}_misrecall.md").write_text(t2.to_markdown())
    return agg


def fig_buffer(dfb, main):
    d = pd.concat([dfb, main[(main.protocol == "P3")].assign(tag="buffer_200")])
    d["mem"] = d.tag.str.replace("buffer_", "").astype(int)
    agg, _ = runner.pooled(d, group=["mem", "method"])
    ms = [m for m in ORDER if m in set(dfb.method)]
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for m in ms:
        a = agg[agg.method == m].sort_values("mem")
        ax.plot(a["mem"], a.macro_f1_mean, marker="o", lw=2, ms=5, label=m,
                color=FAM_COLOR[FAMILY[m]] if m not in ("ER", "GDumb", "Finetune", "ER-ACE") else
                {"ER": "#9cc3f0", "GDumb": "#1a4f8f", "Finetune": "#8c8c8c", "ER-ACE": "#f2a600"}[m])
    ax.set_xscale("log"); ax.set_xticks([50, 100, 200, 500, 1000]); ax.set_xticklabels(["50", "100", "200", "500", "1000"])
    ax.set_xlabel("Replay memory M (samples, total)"); ax.set_ylabel("Macro-F1 (P3 LOPO)"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=2); ax.set_title("Memory budget sweep")
    fig.savefig(FIG / "fig_buffer_sweep.png"); plt.close(fig)
    t = agg.pivot_table(index="method", columns="mem", values="macro_f1_mean").round(3)
    t.to_csv(TAB / "buffer_sweep_macro_f1.csv"); (TAB / "buffer_sweep_macro_f1.md").write_text(t.to_markdown())


def confusion_fig(df, protocol, method, fname):
    d = df[(df.protocol == protocol) & (df.method == method) & (df.seed == 0)]
    yt = np.concatenate(d.y_true.map(np.asarray).to_list()); yp = np.concatenate(d.y_pred.map(np.asarray).to_list())
    cm = np.array(classification_metrics(yt, yp)["confusion"])
    rn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i, j]}\n{rn[i, j]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if rn[i, j] > 0.6 else "#191919")
    short = ["Normal", "Unbal.", "Sensor", "Rubbing", "Misalign."]
    ax.set_xticks(range(5)); ax.set_xticklabels(short, fontsize=8); ax.set_yticks(range(5)); ax.set_yticklabels(short, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False)
    ax.set_title(f"{method}, {protocol} (pooled, seed 0)", fontsize=9)
    fig.savefig(FIG / fname); plt.close(fig)


def dataset_fig():
    from espcl import features
    df, y, esp = features.load_features(ROOT / "data")
    ct = pd.crosstab(df.esp_id, df.label)[CLASS_NAMES]
    ct.to_csv(TAB / "dataset_pump_by_class.csv"); (TAB / "dataset_pump_by_class.md").write_text(ct.to_markdown())
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    v = ct.values
    ax.imshow(np.log1p(v), cmap="Blues")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, str(v[i, j]) if v[i, j] else "-", ha="center", va="center", fontsize=8,
                    color="white" if np.log1p(v[i, j]) > 4.5 else "#191919")
    ax.set_xticks(range(5)); ax.set_xticklabels(["Normal", "Unbal.", "Sensor", "Rubbing", "Misalign."], fontsize=8)
    ax.set_yticks(range(11)); ax.set_yticklabels([f"pump {p}" for p in ct.index], fontsize=8); ax.grid(False)
    ax.set_title("ESPset samples per pump and class (Misalignment only on pumps 4 and 9)", fontsize=9)
    fig.savefig(FIG / "fig_dataset.png"); plt.close(fig)


def split_diagram():
    from espcl import features, splits
    df, y, esp = features.load_features(ROOT / "data")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    def draw(ax, folds, title):
        M = np.zeros((len(folds), 11))
        for i, f in enumerate(folds):
            for p in f["train_pumps"]: M[i, p] = 1
            for p in f["val_pumps"]: M[i, p] = 2
            for p in f["test_pumps"]: M[i, p] = 3
        from matplotlib.colors import ListedColormap
        ax.imshow(M, cmap=ListedColormap(["#ffffff", "#c9dcf5", "#f2a600", "#ec4647"]), vmin=0, vmax=3, aspect="auto")
        ax.set_xticks(range(11)); ax.set_xticklabels([f"{p}{'*' if p in (4, 9) else ''}" for p in range(11)], fontsize=8)
        ax.set_yticks(range(len(folds))); ax.set_yticklabels([f"fold {i}" for i in range(len(folds))], fontsize=7)
        ax.set_xlabel("pump (* = has Misalignment)"); ax.set_title(title, fontsize=9); ax.grid(False)
    draw(axs[0], splits.p2(y, esp), "P2 group k-fold (primary)")
    draw(axs[1], splits.p3(y, esp), "P3 leave-one-pump-out")
    draw(axs[2], splits.p4(y, esp), "P4 leave-3-pumps-out (10 repeats)")
    import matplotlib.patches as mp
    fig.legend(handles=[mp.Patch(color="#c9dcf5", label="train"), mp.Patch(color="#f2a600", label="validation"),
                        mp.Patch(color="#ec4647", label="test")], loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=0.25)
    fig.savefig(FIG / "fig_split_design.png"); plt.close(fig)


if __name__ == "__main__":
    dataset_fig(); split_diagram()
    main = load("main")
    summary = {}
    if main is not None:
        agg, _ = main_tables(main)
        for p in ["P2", "P3", "P4"]:
            per_fold_table(main, p)
        lopo_pump_table(main, ["Joint-LGBM", "Replay-LGBM", "iCaRL", "ER-CB-BFT", "GDumb", "ER"])
        # P8 = Misalignment pumps of LOPO
        p8 = main[(main.protocol == "P3") & (main.test_pumps.isin(["[4]", "[9]"]))].copy()
        p8["protocol"] = "P8"
        a8, _ = runner.pooled(p8, group=["protocol", "method"])
        md_table(sort_methods(a8), ["accuracy", "macro_f1", "balanced_accuracy", "recall_misalignment", "recall_rubbing"],
                 ["method"], TAB / "leaderboard_P8")
        fig_leakage(agg)
        for p in ["P2", "P3"]:
            fig_main_bar(agg, p); fig_pareto(agg, p)
        fig_rmatrix(main, "P2")
        best = agg[agg.protocol == "P3"].sort_values("macro_f1_mean", ascending=False)
        confusion_fig(main, "P3", "Replay-LGBM", "fig_cm_replay_lgbm_P3.png")
        confusion_fig(main, "P3", "iCaRL", "fig_cm_icarl_P3.png")
        confusion_fig(main, "P2", "Replay-LGBM", "fig_cm_replay_lgbm_P2.png")
    for name, fn in [("p2r", lambda d: fig_p2r(d)), ("p5", lambda d: fig_p5(d, main)), ("p7", fig_p7),
                     ("imbalance", lambda d: ablation_table(d, "imbalance_ablation")),
                     ("features", lambda d: ablation_table(d, "feature_ablation")),
                     ("buffer", lambda d: fig_buffer(d, main))]:
        d = load(name)
        if d is not None:
            fn(d)
            print("done", name)
    print("ok")
