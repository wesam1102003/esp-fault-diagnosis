"""Real-time ESP diagnosis service (plan: Student 5 - FastAPI service, WebSocket streaming simulator,
asynchronous model inference queues).

Run:   uvicorn service.app:app --host 0.0.0.0 --port 8000      (from the project folder)
Docs:  http://localhost:8000/docs

Endpoints
  GET  /health                       service status, loaded models, queue depth
  GET  /models                       model registry (paradigm, LOPO macro-F1, input size)
  POST /predict                      {"model": "...", "features": [[...], ...]} -> labels + probabilities
  GET  /metrics                      rolling inference latency (p50/p95/p99) per model, requests served
  WS   /ws/stream?pump=4&model=...&hz=10
       replays ESPset samples of one pump as live telemetry; every message carries the sample's
       harmonic summary, true label, prediction, class probabilities, latency and an alert flag.

Inference runs in a worker pool fed by an asyncio queue, so slow models never block the event loop.
ESPset has no timestamps, so the simulator replays a pump's samples in a seeded random order.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
REG = json.load(open(ROOT / "results" / "models" / "registry.json"))
CLASSES = ["Normal", "Unbalance", "Faulty sensor", "Rubbing", "Misalignment"]
DATA = dict(np.load(ROOT / "data" / "feature_cache.npz"))  # eager: NpzFile re-reads the zip on every access
FEATS = {"A": DATA["A"], "A+H": np.hstack([DATA["A"], DATA["H"]]), "FINE": DATA["F"]}
H_NAMES = list(DATA["H_names"])
Y, ESP = DATA["y"], DATA["esp"]

app = FastAPI(title="ESP fault diagnosis service", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Model:
    def __init__(self, entry):
        self.name, self.entry = entry["model"], entry
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(ROOT / entry["onnx"]), so, providers=["CPUExecutionProvider"])
        outs = [o.name for o in self.sess.get_outputs()]
        self.out = "probabilities" if "probabilities" in outs else outs[-1]
        self.mu = np.array(entry["scaler_mean"], np.float32)
        self.sd = np.array(entry["scaler_std"], np.float32)

    def __call__(self, X):
        Z = ((np.asarray(X, np.float32) - self.mu) / self.sd).astype(np.float32)
        P = self.sess.run([self.out], {"x": Z})[0]
        if not np.allclose(P.sum(1), 1, atol=1e-3):  # logits -> probabilities
            P = np.exp(P - P.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        return P


MODELS = {e["model"]: Model(e) for e in REG if e.get("onnx")}
DEFAULT = "LightGBM (A+H)" if "LightGBM (A+H)" in MODELS else next(iter(MODELS))
LAT = defaultdict(lambda: deque(maxlen=2000))
SERVED = defaultdict(int)
POOL = ThreadPoolExecutor(max_workers=4)
QUEUE: asyncio.Queue | None = None


async def worker():
    loop = asyncio.get_running_loop()
    while True:
        model, X, fut = await QUEUE.get()
        t = time.perf_counter()
        try:
            P = await loop.run_in_executor(POOL, MODELS[model], X)
            LAT[model].append((time.perf_counter() - t) * 1000); SERVED[model] += len(X)
            fut.set_result(P)
        except Exception as e:  # surface errors to the caller
            fut.set_exception(e)
        finally:
            QUEUE.task_done()


@app.on_event("startup")
async def _start():
    global QUEUE
    QUEUE = asyncio.Queue(maxsize=1000)
    for _ in range(4):
        asyncio.create_task(worker())


async def infer(model, X):
    if model not in MODELS:
        raise HTTPException(404, f"unknown model {model}; see /models")
    fut = asyncio.get_running_loop().create_future()
    await QUEUE.put((model, np.atleast_2d(X), fut))
    return await fut


class PredictIn(BaseModel):
    model: str = DEFAULT
    features: list[list[float]]


@app.get("/health")
def health():
    return {"status": "ok", "models": list(MODELS), "queue_depth": QUEUE.qsize() if QUEUE else 0}


@app.get("/models")
def models():
    return [{k: e[k] for k in ("model", "paradigm", "input", "n_features", "lopo_macro_f1")} for e in REG if e.get("onnx")]


@app.post("/predict")
async def predict(req: PredictIn):
    m = MODELS.get(req.model)
    if m is None:
        raise HTTPException(404, f"unknown model {req.model}")
    X = np.asarray(req.features, np.float32)
    if X.ndim != 2 or X.shape[1] != len(m.mu):
        raise HTTPException(422, f"{req.model} expects {len(m.mu)} features per row ({m.entry['input']})")
    P = await infer(req.model, X)
    return {"model": req.model, "labels": [CLASSES[i] for i in P.argmax(1)], "probabilities": P.round(5).tolist()}


@app.get("/metrics")
def metrics():
    out = {}
    for k, v in LAT.items():
        a = np.array(v)
        out[k] = {"requests": len(a), "samples_served": SERVED[k], "p50_ms": float(np.percentile(a, 50)),
                  "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99))}
    return out


@app.websocket("/ws/stream")
async def stream(ws: WebSocket, pump: int = 4, model: str = DEFAULT, hz: float = 10.0, seed: int = 0):
    await ws.accept()
    if model not in MODELS:
        await ws.send_json({"error": f"unknown model {model}"}); await ws.close(); return
    rows = np.where(ESP == pump)[0]
    order = np.random.RandomState(seed).permutation(rows)
    X = FEATS[MODELS[model].entry["input"]]
    i1, i2 = H_NAMES.index("lpeak_1x"), H_NAMES.index("lpeak_2x")
    try:
        for k, r in enumerate(order):
            t = time.perf_counter()
            P = (await infer(model, X[r:r + 1]))[0]
            lat = (time.perf_counter() - t) * 1000
            pred = int(P.argmax())
            await ws.send_json({
                "seq": k, "pump": pump, "row": int(r), "true": CLASSES[int(Y[r])], "pred": CLASSES[pred],
                "correct": pred == int(Y[r]), "alert": pred != 0, "confidence": float(P.max()),
                "probs": dict(zip(CLASSES, P.round(4).tolist())), "latency_ms": round(lat, 3),
                "peak1x_log": float(DATA["H"][r, i1]), "peak2x_log": float(DATA["H"][r, i2]),
                "spectrum_0_4x": DATA["F"][r, ::4].round(3).tolist(),
            })
            await asyncio.sleep(max(0.0, 1.0 / hz - (time.perf_counter() - t)))
        await ws.send_json({"done": True, "n": len(order)})
    except WebSocketDisconnect:
        return
