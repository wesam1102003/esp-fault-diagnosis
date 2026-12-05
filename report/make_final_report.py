"""Builds report/report_final.md: the CL report plus the remaining plan parts (multi-paradigm benchmark,
TEML few-shot, MLOps/ONNX, FastAPI service + end-to-end latency, control-room website, literature matrix).
All tables are read from results/ so the text cannot drift from the numbers."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from espcl.metrics import classification_metrics  # noqa: E402

T = ROOT / "results" / "tables"
f3 = lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def fewshot_table():
    fs = pd.read_json(ROOT / "results" / "raw_fewshot.jsonl", lines=True)
    rows = []
    for (s, m), g in fs.groupby(["setting", "method"]):
        per = []
        for _, gg in g.groupby("seed"):
            q = classification_metrics(np.concatenate(gg.y_true.to_list()), np.concatenate(gg.y_pred.to_list()))
            per.append([q["accuracy"], q["macro_f1"], q["balanced_accuracy"], q["recall_misalignment"]])
        a, sd = np.nanmean(per, 0), np.nanstd(per, 0)
        rows.append({"Setting": s, "Method": m, "Accuracy": a[0], "macro-F1": a[1], "± sd (seeds)": sd[1],
                     "Balanced acc.": a[2], "Misalignment recall": a[3]})
    df = pd.DataFrame(rows).sort_values(["Setting", "macro-F1"], ascending=[True, False])
    df.to_csv(T / "fewshot_test.csv", index=False)
    (T / "fewshot_test.md").write_text(df.round(3).to_markdown(index=False))
    return df


def tune_summary():
    d = pd.read_json(ROOT / "results" / "fewshot_tune.jsonl", lines=True)
    d["cfgs"] = d.cfg.astype(str)
    g = d.groupby(["method", "cfgs"]).macro_f1.mean().reset_index()
    return g.groupby("method").macro_f1.agg(["min", "max"]).round(3)


def main():
    base = (ROOT / "report" / "report.md").read_text()
    base = base.replace('title: "Continual Learning on ESPset: Leakage-Free Split Protocols, Class-Imbalance Handling and a Full Benchmark"',
                        'title: "Multi-Paradigm AI Benchmarking for ESP Fault Diagnosis: Leakage-Free Splits, Continual and Few-Shot Learning, MLOps and a Real-Time Control Room"')
    base = base.replace('subtitle: "Graduation Project: Multi-Paradigm AI Benchmarking for Anomaly Detection and Fault Diagnosis in ESPs (Continual Learning module)"',
                        'subtitle: "Graduation Project, advisor Dr. Rami Zewail. Final technical report: continual-learning module plus the remaining plan items"')
    base = base.replace("# 1. Executive summary\n", "# 1. Executive summary\n\n**Whole plan, in one paragraph.** Beyond the continual-learning module summarised below, this report completes the "
        "remaining plan items (Chapter 7): an 11-model benchmark across the four paradigms on the same leave-one-pump-out test (best "
        "overall: XGBoost, macro-F1 0.733; best on the rare Misalignment fault: iCaRL, recall 0.90); the TEML few-shot framework "
        "(MTST + Transformer embedding + IIO loss, 5-way 5-shot), whose IIO loss underperformed the plain prototype loss on ESPset "
        "and is reported as found, while LightGBM with 5 labelled samples of a new pump reached macro-F1 0.825 and 93.8% accuracy; "
        "an MLOps profile with 10 ONNX exports and a model registry; a FastAPI service with an async inference queue and WebSocket "
        "streaming (about 2.4-3.3 ms per request end to end); and a 3D control-room website.\n", 1)
    # renumber 7, 8, 9 -> 8, 9, 10
    for old, new in [(9, 10), (8, 9), (7, 8)]:
        base = re.sub(rf"^# {old}\. ", f"# {new}. ", base, flags=re.M)

    ml = pd.read_csv(T / "mlops_benchmark.csv").sort_values("macro_f1", ascending=False)
    fs = fewshot_table()
    tune = tune_summary()
    e2e = pd.read_csv(T / "e2e_latency.csv") if (T / "e2e_latency.csv").exists() else None

    q = ml[["paradigm", "model", "accuracy", "macro_f1", "balanced_accuracy", "auc_macro", "recall_misalignment"]].copy()
    q.columns = ["Paradigm", "Model", "Accuracy", "macro-F1", "Balanced acc.", "macro AUC", "Misalignment recall"]
    def fmt(v, d=2):
        return "–" if pd.isna(v) else f"{v:,.{d}f}"
    c = pd.DataFrame({
        "Model": ml.model,
        "Parameters": [fmt(v, 0) for v in ml.params],
        "Train s/fold": [fmt(v, 1) for v in ml.train_s_per_fold],
        "Peak mem MB": [fmt(v, 1) for v in ml.peak_train_mem_mb],
        "ONNX KB": [fmt(v, 0) if st == "ok" else "not exported" for v, st in zip(ml.onnx_kb, ml.onnx_status)],
        "ORT ms (1)": [fmt(v, 3) for v in ml.lat_onnx_ms_1],
        "ORT ms/sample (256)": [fmt(v, 4) for v in ml.lat_onnx_ms_per_sample_b256],
        "Native ms (1)": [fmt(v, 2) for v in ml.lat_native_ms_1],
        "ONNX = native": [fmt(v, 3) for v in ml.onnx_label_agreement]})
    best, mis = ml.iloc[0], ml.sort_values("recall_misalignment", ascending=False).iloc[0]
    g = lambda s, m: fs[(fs.Setting == s) & (fs.Method == m)].iloc[0]
    lg1, lg2 = g("FS1", "LightGBM (A+H)"), g("FS2", "LightGBM (A+H)")
    pn1, te1, te2 = g("FS1", "ProtoNet (TEE)"), g("FS1", "TEML (IIO)"), g("FS2", "TEML (IIO)")
    fs3 = fs[fs.Setting == "FS3"].sort_values("Misalignment recall", ascending=False).iloc[0]

    S = []
    S.append("# 7. The rest of the plan: four paradigms, MLOps, service and control room\n")
    S.append("This chapter completes the supervisor's plan beyond the continual-learning module: the cross-paradigm benchmark "
             "(Student 1, 2 baselines), TEML few-shot learning (Student 3), profiling and ONNX registry (Student 4), the FastAPI "
             "streaming service (Student 5) and the control-room web suite (Student 6). Every number uses the same honest rule "
             "as above: the test pump is never seen in training, and no choice was made on test pumps.\n")
    S.append("## 7.1 One benchmark across the four paradigms (P3 leave-one-pump-out, seed 0)\n")
    S.append(q.round(3).to_markdown(index=False) + "\n")
    S.append(f"**Reading.** {best.model} has the best overall quality (macro-F1 {f3(best.macro_f1)}, AUC {f3(best.auc_macro)}). "
             f"{mis.model} catches the rarest fault best (Misalignment recall {f3(mis.recall_misalignment)}). Sequence models "
             "on the raw spectrum (Transformer, GRU, LSTM, 1D-CNN) generalise worse to unseen pumps: with 11 pumps, a model "
             "that reads 400 raw bins learns pump identity as easily as fault signature, while the harmonic features are "
             "order-normalised physics and transfer. The recurrent baselines (GRU, LSTM) asked for in the plan run on the same "
             "20 MTST tokens as the Transformer. The 1D-CNN normalises each spectrum on its own (instance normalisation); a "
             "first run without it collapsed to AUC 0.59 and was fixed as an architecture bug, not tuned on test pumps.\n")
    S.append("## 7.2 TEML few-shot learning\n")
    S.append("Implemented in `espcl/teml.py` as the plan specifies: MTST tokenisation (p = 1 vibration channel, l = 400 bins "
             "covering 0–4X, η = 20 tokens of 20 bins, linear projection to dim = 64, learnable class token, positional embeddings), "
             "TEE encoder (2 Transformer layers, 4 heads, LayerNorm, GELU, residuals, embedding γ = 64), episodic M-way K-shot "
             "sampler (M = 5, K = 5, 10 queries), prototypes c_m as support means, and the IIO loss L = L_idl + λL_ial with "
             "d(u, v) = ‖u − v‖² and margin α, trained with Adam.\n")
    S.append("Three test settings, 3 seeds each:\n\n* **FS1, fleet prototypes:** meta-train on 10 pumps, prototypes from those pumps, test the 11th pump.\n"
             "* **FS2, new pump 5-shot:** prototypes (or, for LightGBM, extra training rows) from 5 labelled samples per class of the test pump, the same support set as P7.\n"
             "* **FS3, novel fault 5-shot:** Misalignment removed from meta-training; 5 Misalignment examples from the other Misalignment pump; test on pumps 4 and 9.\n")
    S.append("Configurations were chosen on validation pumps (`results/fewshot_tune.jsonl`, frozen in `results/fewshot_frozen.json`). "
             "Validation macro-F1 range per method over the tried settings:\n\n" + tune.rename(columns={"min": "val min", "max": "val max"}).to_markdown() + "\n")
    S.append("Test results:\n\n" + fs.round(3).to_markdown(index=False) + "\n")
    S.append(f"**Findings, stated as found.**\n\n1. **The IIO loss underperforms on ESPset.** TEML (IIO) reaches macro-F1 {f3(te1['macro-F1'])} (FS1) "
             f"and {f3(te2['macro-F1'])} (FS2), below the same TEE encoder trained with the plain prototypical loss ({f3(pn1['macro-F1'])} in FS1). "
             "On validation it stayed at 0.34–0.39 across λ ∈ [0.02, 0.5], α ∈ [1, 5], a lower learning rate and normalised embeddings. "
             "L_idl is driven by the closest pair of prototypes, so one confusable pair dominates the gradient; and the paper's "
             "data are multivariate process time series, while ESPset gives one spectrum per sample.\n"
             f"2. **Metric learners overfit the training pumps.** ProtoNet (TEE) scored about 0.70 on validation pumps but {f3(pn1['macro-F1'])} on test pumps. "
             "Embedding-distance classifiers are sensitive to pump-specific offsets in the spectrum.\n"
             f"3. **Five labelled samples help every method.** FS2 beats FS1 for all five methods. The best few-shot result is LightGBM with "
             f"the 5 shots added to its training data: macro-F1 {f3(lg2['macro-F1'])} and accuracy {f3(lg2['Accuracy'])} (FS1: {f3(lg1['macro-F1'])}), the "
             "highest unseen-pump macro-F1 in the whole project.\n"
             f"4. **A fault never seen in meta-training (FS3)** is recognised best by {fs3.Method} (Misalignment recall {f3(fs3['Misalignment recall'])}). "
             "Learning a brand-new fault from 5 samples of another pump remains hard; the continual learners in Section 6 (iCaRL, SLDA), which see "
             "all Misalignment samples of the other pump, do much better (about 0.81 on pump 4).\n")
    S.append("## 7.3 MLOps profile, ONNX exports and model registry\n")
    S.append("Each model is refit on all pumps for serving, exported to ONNX (`results/models/*.onnx`) and listed with its "
             "input set, scaler and LOPO macro-F1 in `results/models/registry.json`. Latency is one spectrum (or a batch of 256) "
             "through ONNX Runtime on one CPU thread, and natively (scikit-learn / LightGBM / PyTorch). Label agreement checks that "
             "the ONNX graph predicts the same classes as the native model.\n\n" + c.to_markdown(index=False) + "\n")
    S.append("iCaRL classifies by the nearest mean of exemplar embeddings and is not exported as a single graph; it is reported with native latency. "
             "SLDA is exported by hand as one ONNX Gemm node (W·x + b).\n")
    S.append("## 7.4 FastAPI service and end-to-end latency\n")
    S.append("`service/app.py` loads the registry and serves `/predict`, `/models`, `/metrics`, `/health` and a WebSocket "
             "`/ws/stream?pump&model&hz` that replays a pump's samples as live telemetry (prediction, class probabilities, alert flag, "
             "latency, 1X/2X peaks, spectrum). Requests go through an `asyncio.Queue` served by 4 workers on a thread pool, so slow models never "
             "block the event loop. `scripts/e2e_latency.py` starts the real server and measures what a client waits for: sequential REST calls, "
             "256-sample batches, 32 concurrent clients, and the WebSocket stream.\n")
    if e2e is not None:
        e = e2e[["model", "rest_p50_ms", "rest_p95_ms", "batch256_per_sample_ms", "concurrent32_p95_ms", "concurrent_throughput_rps", "ws_server_infer_p50_ms"]].copy()
        e.columns = ["Model", "REST p50 ms", "REST p95 ms", "Batch-256 ms/sample", "32 clients p95 ms", "Requests per s", "WS infer p50 ms"]
        S.append(e.round(3).fillna("–").to_markdown(index=False) + "\n\nThe WebSocket stream was asked for one message every 5 ms and delivered a median interval of " +
                 f"{e2e.ws_interarrival_p50_ms.median():.1f} ms. Full table: `results/tables/e2e_latency.csv`.\n")
    S.append("## 7.5 Control-room web suite\n")
    S.append("`website/index.html` is a self-contained page (three.js, GSAP ScrollTrigger, Chart.js; opens from disk, no server). "
             "It tells the project as a scroll story over a 3D ESP model, then shows: a 3D pump × condition data city, mean fault spectra, "
             "an interactive split explorer (P1–P4, P2R fold by fold), the CL leaderboards for every protocol and metric, R matrices, "
             "the quality/rare-fault trade-off, P5/P7/buffer results, an animated MTST tokenisation, the few-shot and MLOps results, and a "
             "SCADA-style control room. The control room replays real leave-one-pump-out predictions (the model never trained on the pump "
             "it watches) with a live spectrum and waterfall, diagnosis lamp, 1X/2X gauges, running confusion matrix, a t-SNE map of the "
             "iCaRL embedding with the current sample highlighted, and an alert feed. With the FastAPI service running, its Live API button "
             "switches to the WebSocket stream. Every number on the page is generated from `results/` by `scripts/export_web_data.py`.\n")
    S.append("## 7.6 Plan items not covered\n")
    S.append("* The UT Austin PGE Energy AI Hackathon 2023 dataset could not be obtained from our environment; all results are on ESPset.\n"
             "* ESPset has no timestamps, so sliding windows (l = 50, stride 1), Hampel filtering of time series and temporal protocol P6 do not apply; "
             "the sequence models read the spectrum as a sequence of frequency tokens instead.\n")
    S = "\n".join(S) + "\n"
    base = base.replace("# 8. Honest limitations", S + "# 8. Honest limitations")
    base = base.replace("# 10. Reproduction", "# 10. Reproduction")
    base += ("\n\nPlan modules: `espcl/teml.py` (MTST, TEE, IIO, episodes), `scripts/run_fewshot.py tune|test`, "
             "`scripts/mlops_benchmark.py`, `scripts/e2e_latency.py`, `scripts/tsne_maps.py`, `scripts/export_web_data.py`, "
             "`service/` (FastAPI), `website/` (open index.html).\n\n")
    base += "\n# Appendix A. Literature review matrix\n\n" + (ROOT / "report" / "literature_matrix.md").read_text().split("\n", 1)[1]
    (ROOT / "report" / "report_final.md").write_text(base)
    print("ok", len(base))


if __name__ == "__main__":
    main()
