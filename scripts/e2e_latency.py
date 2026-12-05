"""End-to-end latency test of the FastAPI service (plan: "end-to-end latency testing").

Starts uvicorn on a free port, then measures what a client actually waits for:
  * REST /predict, one spectrum per request (sequential), for every registered model
  * REST /predict, 256 spectra per request (throughput)
  * REST /predict under load: 32 concurrent clients (async queue + worker pool)
  * WebSocket /ws/stream: server-side inference latency and client inter-arrival time
Writes results/tables/e2e_latency.{csv,md}.
"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import websockets

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables"


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def pct(a, q):
    return round(float(np.percentile(a, q)), 3)


async def main():
    port = free_port()
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "service.app:app", "--port", str(port), "--log-level", "warning"],
                            cwd=ROOT, env=env)
    base = f"http://127.0.0.1:{port}"
    try:
        async with httpx.AsyncClient(base_url=base, timeout=60) as c:
            for _ in range(120):
                try:
                    if (await c.get("/health")).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                await asyncio.sleep(0.5)
            health = (await c.get("/health")).json()
            models = (await c.get("/models")).json()
            print("health", health)
            data = np.load(ROOT / "data" / "feature_cache.npz")
            feats = {"A": data["A"], "A+H": np.hstack([data["A"], data["H"]]), "FINE": data["F"]}
            rows = []
            rng = np.random.RandomState(0)
            for m in models:
                name, X = m["model"], feats[m["input"]]
                idx = rng.choice(len(X), 300, replace=False)
                # warm-up
                await c.post("/predict", json={"model": name, "features": X[idx[:2]].tolist()})
                single = []
                for i in idx[:200]:
                    t = time.perf_counter()
                    r = await c.post("/predict", json={"model": name, "features": [X[i].tolist()]})
                    single.append((time.perf_counter() - t) * 1000)
                    assert r.status_code == 200, r.text
                t = time.perf_counter()
                for _ in range(5):
                    await c.post("/predict", json={"model": name, "features": X[idx[:256]].tolist()})
                batch_ms = (time.perf_counter() - t) * 1000 / 5

                sem = asyncio.Semaphore(32)  # 32 concurrent clients, 320 requests in total

                async def one(i):
                    async with sem:
                        t0 = time.perf_counter()
                        await c.post("/predict", json={"model": name, "features": [X[i].tolist()]})
                        return (time.perf_counter() - t0) * 1000
                t = time.perf_counter()
                conc = await asyncio.gather(*[one(i) for i in np.tile(idx[:100], 3)[:320]])
                wall = time.perf_counter() - t
                rows.append({"model": name, "paradigm": m.get("paradigm"), "rest_p50_ms": pct(single, 50), "rest_p95_ms": pct(single, 95),
                             "rest_p99_ms": pct(single, 99), "batch256_ms": round(batch_ms, 2),
                             "batch256_per_sample_ms": round(batch_ms / 256, 4),
                             "concurrent32_p95_ms": pct(conc, 95), "concurrent_throughput_rps": round(320 / wall, 1)})
                print(rows[-1])
            server_metrics = (await c.get("/metrics")).json()
        # WebSocket stream
        ws_rows = []
        for m in models[:9]:
            name = m["model"]
            url = f"ws://127.0.0.1:{port}/ws/stream?pump=4&model={name.replace(' ', '%20').replace('+', '%2B')}&hz=200"
            lat, gaps, n, last = [], [], 0, None
            async with websockets.connect(url, max_size=2 ** 22) as ws:
                while n < 150:
                    msg = json.loads(await ws.recv())
                    if "error" in msg or msg.get("done"):
                        print(name, msg); break
                    now = time.perf_counter()
                    if last is not None:
                        gaps.append((now - last) * 1000)
                    last = now; n += 1; lat.append(msg["latency_ms"])
            if lat:
                ws_rows.append({"model": name, "ws_msgs": n, "ws_server_infer_p50_ms": pct(lat, 50), "ws_server_infer_p95_ms": pct(lat, 95),
                                "ws_interarrival_p50_ms": pct(gaps, 50), "ws_target_interval_ms": 5.0})
        df = pd.DataFrame(rows).merge(pd.DataFrame(ws_rows), on="model", how="left")
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT / "e2e_latency.csv", index=False)
        (OUT / "e2e_latency.md").write_text(
            "End-to-end latency through the FastAPI service (HTTP on localhost, ONNX Runtime, 1 intra-op thread, "
            "4 async workers; 4-core CPU container).\n\n" + df.to_markdown(index=False) +
            "\n\nServer-side rolling metrics:\n\n```json\n" + json.dumps(server_metrics, indent=1)[:3000] + "\n```\n")
        print(df.to_string())
    finally:
        proc.terminate(); proc.wait(10)


if __name__ == "__main__":
    asyncio.run(main())
