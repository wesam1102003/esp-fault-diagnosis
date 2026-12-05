"""TEML: Transformer-Enhanced Meta-Learning (Li et al., ESWA 2025) adapted to ESPset.

Plan sections 2.1-2.3:
  MTST   x (N, p, l) is cut into eta segments of length l/eta, each projected by W (l/eta -> dim),
         a learnable class token x0 is prepended and positional embeddings P_seq are added.
  TEE    multi-head self-attention encoder (LayerNorm, GELU, residuals) -> z = f_phi(x) (N, gamma)
  IIO    episodic M-way K-shot training, prototypes c_m = mean of support embeddings,
         L = L_idl + lambda * L_ial with squared Euclidean distance,
         L_ial = sum_m 1/|Q_m| sum_q d(f(x_q), c_m)                                (compactness)
         L_idl = sum_m sum_q [ d(f(x_q), c_m) - min_{c1 != c2} d(c1, c2) + alpha ]_+  (margin)

ESPset adaptation (documented in the report): ESPset gives one order-normalised spectrum per
sample, not a multivariate time series. The "sequence" axis is the order axis: the 0-4X log
spectrum pooled to 400 bins (0.01X each); p = 1 sensor channel; eta = 20 tokens of 0.2X.
The paper's per-variable tokenisation collapses to a single variable, so the class token
summarises the 20 frequency tokens.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MTST(nn.Module):
    def __init__(self, p=1, l=400, eta=20, dim=64):
        super().__init__()
        assert l % eta == 0
        self.p, self.l, self.eta, self.seg = p, l, eta, l // eta
        self.W = nn.Linear(self.seg, dim)
        self.cls = nn.Parameter(torch.zeros(1, p, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, p, eta + 1, dim) * 0.02)

    def forward(self, x):  # x: (N, p, l)
        N = x.shape[0]
        xs = x.reshape(N, self.p, self.eta, self.seg)          # eq. (1)
        tok = self.W(xs)                                        # x_seq . W
        X = torch.cat([self.cls.expand(N, -1, -1, -1), tok], 2)  # eq. (2)
        return X + self.pos                                     # eq. (3)


class TEE(nn.Module):
    def __init__(self, p=1, l=400, eta=20, dim=64, heads=4, layers=2, gamma=64, dropout=0.1):
        super().__init__()
        self.tok = MTST(p, l, eta, dim)
        enc = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout, activation="gelu",
                                         batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(dim * p)
        self.out = nn.Linear(dim * p, gamma)
        self.p = p
        self.last_attn = None

    def forward(self, x, return_attn=False):
        T = self.tok(x)                               # (N, p, eta+1, dim)
        N, p, t, d = T.shape
        H = self.enc(T.reshape(N * p, t, d))          # per-variable sequences
        cls = H[:, 0].reshape(N, p * d)
        return self.out(self.norm(cls))

    @torch.no_grad()
    def cls_attention(self, x):
        """Attention of the class token over the frequency tokens in the last layer."""
        T = self.tok(x)
        N, p, t, d = T.shape
        h = T.reshape(N * p, t, d)
        for i, layer in enumerate(self.enc.layers):
            hn = layer.norm1(h)
            if i == len(self.enc.layers) - 1:
                _, w = layer.self_attn(hn, hn, hn, need_weights=True, average_attn_weights=True)
                return w[:, 0, 1:].reshape(N, p, t - 1).mean(1).numpy()
            h = layer(h)


class MLPEnc(nn.Module):
    """Ablation encoder (no tokenisation / attention)."""
    def __init__(self, l=400, gamma=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(l, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.GELU(),
                                 nn.Linear(128, gamma))

    def forward(self, x):
        return self.net(x.flatten(1))


def sqdist(a, b):
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)


def iio_loss(zq, yq, protos, lam=0.5, alpha=1.0):
    """L = L_idl + lambda * L_ial (plan eqs. 6-8). yq indexes rows of protos."""
    d = sqdist(zq, protos)                                    # (Q, M)
    dpos = d.gather(1, yq[:, None]).squeeze(1)                # d(f(x_q), c_m)
    M = protos.shape[0]
    pd_ = sqdist(protos, protos) + torch.eye(M) * 1e9
    dmin = pd_.min()                                          # min_{c1 != c2} d(c1, c2)
    l_ial = sum(dpos[yq == m].mean() for m in range(M) if (yq == m).any())
    l_idl = F.relu(dpos - dmin + alpha).sum() / M
    return l_idl + lam * l_ial


def proto_ce_loss(zq, yq, protos):
    return F.cross_entropy(-sqdist(zq, protos), yq)


class EpisodeSampler:
    def __init__(self, X, y, M=5, K=5, Q=5, seed=0):
        self.X, self.y = X, y
        self.cls = [c for c in np.unique(y)]
        self.idx = {c: np.where(y == c)[0] for c in self.cls}
        self.M, self.K, self.Q = min(M, len(self.cls)), K, Q
        self.rng = np.random.RandomState(seed)

    def sample(self):
        cs = self.rng.choice(self.cls, self.M, replace=False)
        s, q, ys, yq = [], [], [], []
        for j, c in enumerate(cs):
            ii = self.idx[c]
            rep = len(ii) < self.K + self.Q
            pick = self.rng.choice(ii, self.K + self.Q, replace=rep)
            s += list(pick[:self.K]); q += list(pick[self.K:])
            ys += [j] * self.K; yq += [j] * self.Q
        return (torch.tensor(self.X[s]), torch.tensor(ys), torch.tensor(self.X[q]), torch.tensor(yq), cs)


class FewShotLearner:
    """Meta-trains an encoder episodically, then classifies by nearest prototype."""

    def __init__(self, l=400, encoder="teml", loss="iio", episodes=1500, M=5, K=5, Q=5, lr=1e-3,
                 lam=0.5, alpha=1.0, seed=0, eta=20, dim=64, layers=2, heads=4, normalize=False, scale=4.0):
        torch.manual_seed(seed)
        self.enc = TEE(1, l, eta, dim, heads, layers) if encoder == "teml" else MLPEnc(l)
        self.encoder, self.loss = encoder, loss
        self.episodes, self.M, self.K, self.Q = episodes, M, K, Q
        self.lr, self.lam, self.alpha, self.seed = lr, lam, alpha, seed
        self.normalize, self.scale = normalize, scale

    def _z(self, x):
        z = self.enc(x)
        # optional: embeddings on a sphere of radius `scale` keep squared distances bounded, which
        # stops the compactness term of IIO from shrinking the whole space
        return F.normalize(z, dim=1) * self.scale if self.normalize else z

    def _x(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)
        return X[:, None, :] if self.encoder == "teml" else X

    def fit(self, X, y):
        smp = EpisodeSampler(X, y, self.M, self.K, self.Q, self.seed)
        opt = torch.optim.Adam(self.enc.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.episodes)
        self.enc.train()
        self.history = []
        for ep in range(self.episodes):
            xs, ys, xq, yq, _ = smp.sample()
            z = self._z(self._x(torch.cat([xs, xq])))
            zs, zq = z[:len(ys)], z[len(ys):]
            protos = torch.stack([zs[ys == m].mean(0) for m in range(smp.M)])   # eq. (5)
            if self.loss == "iio":
                loss = iio_loss(zq, yq, protos, self.lam, self.alpha)
            elif self.loss == "iio+ce":
                loss = iio_loss(zq, yq, protos, self.lam, self.alpha) + proto_ce_loss(zq, yq, protos)
            else:  # ProtoNet
                loss = proto_ce_loss(zq, yq, protos)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if ep % 100 == 0:
                self.history.append(float(loss))
        self.enc.eval()
        return self

    @torch.no_grad()
    def embed(self, X, bs=512):
        return torch.cat([self._z(self._x(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()

    def set_support(self, Xs, ys):
        Z = self.embed(Xs)
        self.classes = np.unique(ys)
        self.protos = np.stack([Z[ys == c].mean(0) for c in self.classes])
        return self

    def predict(self, X):
        Z = self.embed(X)
        d = ((Z[:, None, :] - self.protos[None]) ** 2).sum(-1)
        return self.classes[d.argmin(1)]
