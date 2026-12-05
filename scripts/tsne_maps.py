"""t-SNE latent maps for the control room: (a) engineered A+H feature space, (b) iCaRL embedding
(continual model trained through the 3 stages on all pumps). 2,500 points: every fault sample +
a random subset of Normal."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from espcl import features, methods as M
from espcl.pipeline import S1
from sklearn.manifold import TSNE
import torch; torch.set_num_threads(2)
CACHE = ROOT / "data" / "feature_cache.npz"

X, y, esp, _ = features.load_cache(CACHE, "A+H")
Z = ((X - X.mean(0)) / (X.std(0) + 1e-6)).astype(np.float32)
rng = np.random.RandomState(0)
keep = np.concatenate([np.where(y != 0)[0], rng.choice(np.where(y == 0)[0], 2500 - (y != 0).sum(), replace=False)])
cfg = json.load(open(ROOT / "results" / "frozen_config.json"))["methods"]["iCaRL"]
L = M.build("iCaRL", Z.shape[1], seed=0, **cfg)
for cls in S1:
    r = np.isin(y, cls); L.fit_stage(Z[r], y[r], cls)
E = L._emb(Z[keep])
out = {"row": keep.tolist(), "y": y[keep].tolist(), "pump": esp[keep].tolist()}
for name, A in [("features", Z[keep]), ("icarl", E)]:
    T = TSNE(2, perplexity=35, init="pca", random_state=0).fit_transform(A)
    T = (T - T.min(0)) / (T.max(0) - T.min(0))
    out[name] = T.round(4).tolist()
json.dump(out, open(ROOT / "results" / "tsne.json", "w"))
print("ok", len(keep))
