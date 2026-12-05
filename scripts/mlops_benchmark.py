"""MLOps benchmark across the four paradigms (plan: 'Profile computational latency, parameter counts,
memory usage, and F1/AUC metrics across paradigms' + 'manage ONNX exports').

For every model:
  quality  : LOPO (P3, 11 folds, seed 0) pooled accuracy, macro-F1, balanced accuracy, macro AUC (OvR)
  cost     : training time (mean per fold), parameter count / model size, peak RSS during training
  serving  : model refit on all pumps, exported to ONNX (models/*.onnx), single-sample and
             batch-256 latency in PyTorch / native and in ONNX Runtime, ONNX vs native max |diff|
Outputs: results/tables/mlops_benchmark.{csv,md}, results/models/*.onnx, results/models/registry.json
"""
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from espcl import features, splits, teml  # noqa: E402
from espcl.metrics import classification_metrics  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(1)
CACHE = ROOT / "data" / "feature_cache.npz"
MOD = ROOT / "results" / "models"; MOD.mkdir(parents=True, exist_ok=True)
TAB = ROOT / "results" / "tables"
FS = json.load(open(ROOT / "results" / "fewshot_frozen.json")) if (ROOT / "results" / "fewshot_frozen.json").exists() else {}


def std_fit(X, rows):
    return X[rows].mean(0), X[rows].std(0) + 1e-6


def auc_macro(y, P):
    from sklearn.metrics import roc_auc_score
    aucs = []
    for c in range(5):
        if 0 < (y == c).sum() < len(y):
            aucs.append(roc_auc_score(y == c, P[:, c]))
    return float(np.mean(aucs))


# ---------------------------------------------------------------- neural classifiers
class TransformerClf(nn.Module):
    """Paradigm 2: supervised temporal/sequence Transformer on MTST tokens (CE head)."""
    def __init__(self):
        super().__init__()
        self.enc = teml.TEE(1, 400, 20, 64, 4, 2, 64)
        self.head = nn.Linear(64, 5)

    def forward(self, x):
        return self.head(self.enc(x[:, None, :]))


class RNNClf(nn.Module):
    """Paradigm 2 baseline from the plan: recurrent network (GRU/LSTM) over the same 20 MTST tokens."""
    def __init__(self, cell="GRU"):
        super().__init__()
        self.rnn = (nn.GRU if cell == "GRU" else nn.LSTM)(20, 64, num_layers=2, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(64)
        self.head = nn.Linear(64, 5)

    def forward(self, x):
        h, _ = self.rnn(x.reshape(x.shape[0], 20, 20))
        return self.head(self.norm(h[:, -1]))


class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(1, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 5))

    def forward(self, x):
        # instance-normalise each spectrum so the convolutions see its shape (v2: the first run, fed per-bin
        # standardised input only, collapsed to LOPO AUC 0.59)
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
        return self.net(x[:, None, :])


def train_torch(model, X, y, epochs=30, bs=128, lr=1e-3, seed=0):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    cnt = np.bincount(y, minlength=5).astype(float)
    w = torch.tensor((cnt.sum() / (cnt > 0).sum()) / np.maximum(cnt, 1), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    model.train()
    for _ in range(epochs * int(np.ceil(len(y) / bs))):
        b = rng.randint(0, len(y), bs)
        loss = F.cross_entropy(model(Xt[b]), yt[b], weight=w)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


class ProtoWrap(nn.Module):
    """TEML encoder + fixed prototypes -> logits = -squared distance (exportable)."""
    def __init__(self, enc, protos):
        super().__init__()
        self.enc = enc
        self.register_buffer("P", torch.tensor(protos, dtype=torch.float32))

    def forward(self, x):
        z = self.enc(x[:, None, :])
        return -((z[:, None, :] - self.P[None]) ** 2).sum(-1)


# ---------------------------------------------------------------- model zoo
def make(name):
    """Returns (feature_set, fit(X,y,seed)->predictor with .proba(X), .export(path,d) and .n_params)."""
    if name in ("Random Forest (A)", "XGBoost (A)", "LightGBM (A+H)"):
        fs = "A" if "(A)" in name else "A+H"

        def fit(X, y, seed):
            cnt = np.bincount(y, minlength=5).astype(float); w = (cnt.sum() / 5) / np.maximum(cnt, 1)
            if name.startswith("Random"):
                from sklearn.ensemble import RandomForestClassifier
                m = RandomForestClassifier(300, class_weight="balanced", n_jobs=1, random_state=seed).fit(X, y)
            elif name.startswith("XGB"):
                import xgboost as xgb
                m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                                      colsample_bytree=0.8, n_jobs=1, random_state=seed).fit(X, y, sample_weight=w[y])
            else:
                import lightgbm as lgb
                m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                       n_jobs=1, verbose=-1).fit(X, y, sample_weight=w[y])
            m.proba = m.predict_proba
            m.n_params = None
            return m
        return fs, fit, "Classical"
    if name in ("Transformer (MTST, CE)", "1D-CNN (spectrum)", "GRU (MTST tokens)", "LSTM (MTST tokens)"):
        def fit(X, y, seed):
            net = (TransformerClf() if name.startswith("Transformer") else CNN1D() if name.startswith("1D")
                   else RNNClf(name.split(" ")[0]))
            m = train_torch(net, X, y, epochs=30 if name.startswith("1D") else 20, seed=seed)
            m.proba = lambda Z, m=m: torch.softmax(m(torch.tensor(Z)), 1).detach().numpy()
            m.n_params = sum(p.numel() for p in m.parameters())
            object.__setattr__(m, "torch_module", m)  # plain attribute, not a registered submodule
            return m
        return "FINE", fit, "Sequential DL"
    if name == "TEML encoder + ProtoNet (few-shot)":
        def fit(X, y, seed):
            cfg = dict(encoder="teml", loss="proto"); cfg.update(FS.get("ProtoNet (TEE)", {}))
            fl = teml.FewShotLearner(seed=seed, **cfg).fit(X, y).set_support(X, y)
            protos = np.zeros((5, fl.protos.shape[1]), np.float32); protos[fl.classes] = fl.protos
            w = ProtoWrap(fl.enc, protos).eval()
            w.proba = lambda Z, w=w: torch.softmax(w(torch.tensor(Z)) / 10, 1).detach().numpy()
            w.n_params = sum(p.numel() for p in fl.enc.parameters())
            object.__setattr__(w, "torch_module", w)
            return w
        return "FINE", fit, "Few-shot meta-learning"
    if name in ("iCaRL (CL, M=200)", "SLDA (CL, no memory)", "Replay-LGBM (CL, M=200)"):
        from espcl import methods as M
        from espcl.pipeline import S1
        key = name.split(" ")[0]
        frozen = json.load(open(ROOT / "results" / "frozen_config.json"))["methods"][key]

        def fit(X, y, seed):
            L = M.build(key, X.shape[1], seed=seed, **frozen)
            for cls in S1:
                r = np.isin(y, cls); L.fit_stage(X[r], y[r], cls)

            def proba(Z, L=L):
                if key == "SLDA":
                    s = Z @ L.W.T + L.b
                elif key == "iCaRL":
                    E = L._emb(Z); s = -((E[:, None] - L.means[None]) ** 2).sum(-1) * 10
                else:
                    p = np.zeros((len(Z), 5)); p[:, L.clf.classes_] = L.clf.predict_proba(Z); return p
                s = s - s.max(1, keepdims=True); e = np.exp(s); return e / e.sum(1, keepdims=True)
            L.proba = proba
            L.n_params = (sum(p.numel() for p in L.model.parameters()) if key == "iCaRL" else
                          (L.W.size + L.b.size + L.S.size) if key == "SLDA" else None)
            L.predict_labels = L.predict
            return L
        return "A+H", fit, "Continual learning"
    raise ValueError(name)


MODELS = ["Random Forest (A)", "XGBoost (A)", "LightGBM (A+H)", "Transformer (MTST, CE)", "GRU (MTST tokens)",
          "LSTM (MTST tokens)", "1D-CNN (spectrum)",
          "TEML encoder + ProtoNet (few-shot)", "iCaRL (CL, M=200)", "SLDA (CL, no memory)", "Replay-LGBM (CL, M=200)"]


def export_onnx(name, m, d, path):
    try:
        if hasattr(m, "torch_module"):
            torch.onnx.export(m.torch_module, torch.zeros(1, d), str(path), input_names=["x"], output_names=["logits"],
                              dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
        elif "SLDA" in name:
            # linear discriminant = one Gemm node
            from onnx import helper, TensorProto, numpy_helper
            W = numpy_helper.from_array(m.W.astype(np.float32), "W"); b = numpy_helper.from_array(m.b.astype(np.float32), "b")
            g = helper.make_graph([helper.make_node("Gemm", ["x", "W", "b"], ["logits"], transB=1)], "slda",
                                  [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", d])],
                                  [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["n", 5])], [W, b])
            import onnx
            mdl = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); mdl.ir_version = 8  # ORT 1.2x reads IR <= 10
            onnx.save(mdl, str(path))
        elif "iCaRL" in name:
            return None, "NCM over exemplar means (export encoder only)"
        else:
            clf = m if not hasattr(m, "clf") else m.clf
            from onnxmltools.convert.common.data_types import FloatTensorType
            if "LGBM" in name or "LightGBM" in name:
                import onnxmltools
                onx = onnxmltools.convert_lightgbm(clf, initial_types=[("x", FloatTensorType([None, d]))], target_opset=15,
                                                   zipmap=False)
            elif "XGB" in name:
                import onnxmltools
                onx = onnxmltools.convert_xgboost(clf, initial_types=[("x", FloatTensorType([None, d]))], target_opset=15)
            else:
                from skl2onnx import convert_sklearn
                from skl2onnx.common.data_types import FloatTensorType as FT
                onx = convert_sklearn(clf, initial_types=[("x", FT([None, d]))], options={id(clf): {"zipmap": False}},
                                      target_opset=15)
            open(path, "wb").write(onx.SerializeToString())
        return path, "ok"
    except Exception as e:  # report, never hide
        return None, f"failed: {type(e).__name__}: {str(e)[:80]}"


def latency(fn, X, reps=200):
    fn(X[:1])
    t = time.perf_counter()
    for i in range(reps):
        fn(X[i % len(X):i % len(X) + 1])
    one = (time.perf_counter() - t) / reps * 1000
    B = X[:256]
    t = time.perf_counter()
    for _ in range(10):
        fn(B)
    batch = (time.perf_counter() - t) / 10 * 1000 / len(B)
    return one, batch


def main():
    rows, registry = [], []
    only = sys.argv[1:]
    models = only or MODELS
    _, y, esp, _ = features.load_cache(CACHE, "A")
    folds = splits.p3(y, esp)
    for name in models:
        fs, fit, paradigm = make(name)
        X, _, _, _ = features.load_cache(CACHE, fs)
        yt, yp, P, tt, peaks = [], [], [], [], []
        raw = name.startswith("1D-CNN")  # CNN reads the log spectrum as is (+ instance norm); per-bin z-scoring made it underfit (train macro-F1 0.41)
        scale = (lambda X, r: (np.zeros(X.shape[1]), np.ones(X.shape[1]))) if raw else std_fit
        for f in folds:
            mu, sd = scale(X, f["train"]); Z = ((X - mu) / sd).astype(np.float32)
            tracemalloc.start(); t0 = time.perf_counter()
            m = fit(Z[f["train"]], y[f["train"]], 0)
            tt.append(time.perf_counter() - t0); peaks.append(tracemalloc.get_traced_memory()[1] / 2 ** 20); tracemalloc.stop()
            pr = m.proba(Z[f["test"]])
            P.append(pr); yt.append(y[f["test"]])
            yp.append(m.predict_labels(Z[f["test"]]) if hasattr(m, "predict_labels") else pr.argmax(1))
        yt, yp, P = np.concatenate(yt), np.concatenate(yp), np.concatenate(P)
        q = classification_metrics(yt, yp)
        # serving model on all pumps
        allr = np.arange(len(y)); mu, sd = scale(X, allr); Z = ((X - mu) / sd).astype(np.float32)
        m = fit(Z, y, 0)
        nat_one, nat_b = latency(lambda B: m.proba(B), Z)
        slug = name.split(" ")[0].lower().replace("-", "_")
        path, status = export_onnx(name, m, Z.shape[1], MOD / f"{slug}.onnx")
        ort_one = ort_b = size = diff = np.nan
        if path is not None:
            import onnxruntime as ort
            so = ort.SessionOptions(); so.intra_op_num_threads = 1
            s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            outs = [o.name for o in s.get_outputs()]
            oname = "probabilities" if "probabilities" in outs else outs[-1]
            run = lambda B: s.run([oname], {"x": B})[0]
            ort_one, ort_b = latency(run, Z)
            size = os.path.getsize(path) / 1024
            o = run(Z[:256]); ref = m.proba(Z[:256])
            if o.shape == ref.shape and not np.allclose(o.sum(1), 1, atol=1e-3):  # logits
                o = np.exp(o - o.max(1, keepdims=True)); o /= o.sum(1, keepdims=True)
            agree = float((o.argmax(1) == ref.argmax(1)).mean())
            diff = agree
        rows.append({"paradigm": paradigm, "model": name, "input": fs,
                     "accuracy": q["accuracy"], "macro_f1": q["macro_f1"], "balanced_accuracy": q["balanced_accuracy"],
                     "auc_macro": auc_macro(yt, P), "recall_misalignment": q["recall_misalignment"],
                     "train_s_per_fold": float(np.mean(tt)), "peak_train_mem_mb": float(np.max(peaks)),
                     "params": m.n_params, "onnx_kb": size, "onnx_status": status,
                     "lat_native_ms_1": nat_one, "lat_native_ms_per_sample_b256": nat_b,
                     "lat_onnx_ms_1": ort_one, "lat_onnx_ms_per_sample_b256": ort_b, "onnx_label_agreement": diff})
        registry.append({"model": name, "paradigm": paradigm, "onnx": str(path.relative_to(ROOT)) if path else None,
                         "input": fs, "n_features": int(Z.shape[1]), "scaler_mean": mu.tolist(), "scaler_std": sd.tolist(),
                         "classes": ["Normal", "Unbalance", "Faulty sensor", "Rubbing", "Misalignment"],
                         "lopo_macro_f1": q["macro_f1"]})
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k not in ("paradigm",)}, flush=True)
        pd.DataFrame(rows).to_csv(TAB / ("mlops_benchmark.partial%s.csv" % ("_rerun" if only else "")), index=False)
    df = pd.DataFrame(rows)
    if only and (TAB / "mlops_benchmark.csv").exists():  # merge into the existing benchmark
        old = pd.read_csv(TAB / "mlops_benchmark.csv"); old = old[~old.model.isin(only)]
        df = pd.concat([old, df], ignore_index=True)
        reg_old = [e for e in json.load(open(MOD / "registry.json")) if e["model"] not in only]
        registry = reg_old + registry
    df.to_csv(TAB / "mlops_benchmark.csv", index=False)
    (TAB / "mlops_benchmark.md").write_text(df.round(4).to_markdown(index=False))
    json.dump(registry, open(MOD / "registry.json", "w"))


if __name__ == "__main__":
    main()
