# ESP fault-diagnosis service (FastAPI + ONNX Runtime)

Low-latency inference for the models benchmarked in this project (end-to-end REST p50 2.4–3.3 ms on localhost, see `results/tables/e2e_latency.md`). Every model is exported to ONNX by
`scripts/mlops_benchmark.py` and listed in `results/models/registry.json` (input feature set, scaler, LOPO macro-F1).

## Run

```bash
pip install -r service/requirements.txt
uvicorn service.app:app --host 0.0.0.0 --port 8000     # run from the project folder
```

Open http://localhost:8000/docs for the interactive API.

| Endpoint | What it does |
|---|---|
| `GET /health` | status, loaded models, inference-queue depth |
| `GET /models` | model registry: paradigm, input set, number of features, LOPO macro-F1 |
| `POST /predict` | `{"model": "LightGBM (A+H)", "features": [[...45 values...]]}` → labels and class probabilities |
| `GET /metrics` | rolling p50 / p95 / p99 inference latency per model |
| `WS /ws/stream?pump=4&model=iCaRL&hz=10` | replays one pump's samples as live telemetry: prediction, probabilities, alert flag, latency, 1X/2X peaks, spectrum |

Requests go through an `asyncio.Queue` served by 4 workers on a thread pool, so a slow model never blocks the event loop.
ESPset has no timestamps, so the simulator plays a pump's samples in a seeded random order.

The website's control room (`docs/index.html`, section "Control room") has a **Live API** button that connects to
`ws://localhost:8000/ws/stream` when this service is running; otherwise it replays the offline leave-one-pump-out predictions.

Note: the served models are trained on all 11 pumps (deployment setting). The unseen-pump quality of each model is the
`lopo_macro_f1` field in `/models`, measured before the final fit.

## End-to-end latency test

```bash
python scripts/e2e_latency.py      # starts uvicorn, measures REST, batch, 32-client concurrency and WebSocket
```
Results: `results/tables/e2e_latency.md`.
