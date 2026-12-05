"""Continual-learning strategies for class-incremental ESP fault diagnosis.

All strategies share one interface:
    learner.fit_stage(X, y, new_classes)      # X: scaled features of the current stage only
    learner.predict(X)                        # over all classes seen so far
    learner.calibrate(Xc, yc)                 # optional few-shot calibration (P7)
A strategy may only keep (a) its model parameters and (b) a replay buffer of at most
`mem` samples in total. Bounds (joint / cumulative) are labelled as such.

Imbalance handling for neural strategies is selected by `loss`:
    ce       plain cross-entropy
    wce      inverse-frequency class-weighted CE
    focal    focal loss (gamma=2) with class weights
    bsm      balanced softmax (logit adjustment by the log class prior of the training batch
             distribution, Ren et al. 2020 / Menon et al. 2021); prediction uses raw logits
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLS = 5


# ---------------------------------------------------------------- backbone
class MLP(nn.Module):
    def __init__(self, d_in, hidden=128, n_out=N_CLS, dropout=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, n_out)

    def features(self, x):
        return self.body(x)

    def forward(self, x):
        return self.head(self.body(x))


def _mask(logits, seen):
    m = torch.full((logits.shape[1],), float("-inf"), device=logits.device)
    m[list(seen)] = 0.0
    return logits + m


def class_counts(y, n=N_CLS):
    return np.bincount(np.asarray(y, int), minlength=n).astype(float)


def make_loss(kind, counts, seen):
    counts = np.asarray(counts, float)
    seen = sorted(seen)
    present = counts > 0
    w = np.zeros(N_CLS)
    w[present] = (counts[present].sum() / present.sum()) / counts[present]
    w_t = torch.tensor(w, dtype=torch.float32)
    prior = np.full(N_CLS, 1e-8)
    prior[present] = counts[present] / counts[present].sum()
    logp = torch.tensor(np.log(prior), dtype=torch.float32)

    def fn(logits, y, restrict=None):
        cls = seen if restrict is None else sorted(restrict)
        if kind == "bsm":
            lg = _mask(logits + logp, cls)
            return F.cross_entropy(lg, y)
        lg = _mask(logits, cls)
        if kind == "ce":
            return F.cross_entropy(lg, y)
        if kind == "wce":
            return F.cross_entropy(lg, y, weight=w_t)
        if kind == "focal":
            logp_ = F.log_softmax(lg, 1).gather(1, y[:, None]).squeeze(1)
            pt = logp_.exp()
            return (-(w_t[y]) * (1 - pt) ** 2 * logp_).sum() / w_t[y].sum()
        raise ValueError(kind)
    return fn


# ---------------------------------------------------------------- buffers
class ClassBalancedBuffer:
    """Greedy class-balanced memory (GDumb-style): total size mem, equal quota per seen class,
    random eviction from the largest class."""

    def __init__(self, mem, rng):
        self.mem, self.rng = mem, rng
        self.X = np.zeros((0, 0), np.float32)
        self.y = np.zeros(0, int)

    def add(self, X, y):
        if self.X.size == 0:
            self.X = np.zeros((0, X.shape[1]), np.float32)
        Xa = np.vstack([self.X, X]); ya = np.concatenate([self.y, y])
        cls = np.unique(ya)
        quota = self.mem // len(cls)
        keep = []
        spare = self.mem
        sizes = {c: (ya == c).sum() for c in cls}
        # classes smaller than quota keep everything; redistribute leftovers
        alloc = {c: min(sizes[c], quota) for c in cls}
        left = self.mem - sum(alloc.values())
        for c in sorted(cls, key=lambda c: sizes[c]):
            extra = min(left, sizes[c] - alloc[c])
            alloc[c] += extra; left -= extra
        for c in cls:
            ci = np.where(ya == c)[0]
            keep.extend(self.rng.choice(ci, alloc[c], replace=False))
        keep = np.array(sorted(keep), int)
        self.X, self.y = Xa[keep], ya[keep]

    def __len__(self):
        return len(self.y)


class ReservoirBuffer:
    def __init__(self, mem, rng):
        self.mem, self.rng, self.n_seen = mem, rng, 0
        self.X = None; self.y = np.zeros(0, int); self.extra = None

    def add(self, X, y, extra=None):
        if self.X is None:
            self.X = np.zeros((0, X.shape[1]), np.float32)
            if extra is not None:
                self.extra = np.zeros((0, extra.shape[1]), np.float32)
        for i in range(len(y)):
            self.n_seen += 1
            if len(self.y) < self.mem:
                self.X = np.vstack([self.X, X[i:i + 1]]); self.y = np.append(self.y, y[i])
                if extra is not None:
                    self.extra = np.vstack([self.extra, extra[i:i + 1]])
            else:
                j = self.rng.randint(self.n_seen)
                if j < self.mem:
                    self.X[j] = X[i]; self.y[j] = y[i]
                    if extra is not None:
                        self.extra[j] = extra[i]

    def __len__(self):
        return len(self.y)


# ---------------------------------------------------------------- base neural learner
class NeuralLearner:
    name = "base"
    uses_memory = False

    def __init__(self, d_in, seed=0, loss="bsm", lr=1e-3, epochs=30, min_steps=300, batch=128,
                 mem=200, hidden=128, wd=1e-4, **kw):
        self.seed, self.loss_kind, self.lr, self.epochs = seed, loss, lr, epochs
        self.min_steps, self.batch, self.mem, self.wd = min_steps, batch, mem, wd
        self.rng = np.random.RandomState(seed)
        torch.manual_seed(seed)
        self.model = MLP(d_in, hidden)
        self.seen: list[int] = []
        self.kw = kw

    # number of optimisation steps for a stage of n samples
    def _steps(self, n):
        return max(self.min_steps, int(np.ceil(n / self.batch)) * self.epochs)

    def _opt(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)

    def _batch(self, n, size=None):
        size = size or self.batch
        return self.rng.randint(0, n, min(size, max(n, 1)) if n < size else size)

    def predict_logits(self, X):
        self.model.eval()
        with torch.no_grad():
            return _mask(self.model(torch.tensor(X)), self.seen).numpy()

    def predict(self, X):
        return self.predict_logits(X).argmax(1)

    def calibrate(self, Xc, yc, steps=100):
        """Few-shot calibration: fine-tune the head on calibration samples mixed with memory."""
        if len(yc) == 0:
            return
        Xm, ym = Xc, yc
        if getattr(self, "buffer", None) is not None and len(self.buffer):
            Xm = np.vstack([self.buffer.X, Xc]); ym = np.concatenate([self.buffer.y, yc])
        seen = sorted(set(self.seen))
        lossf = make_loss("wce", class_counts(ym), seen)
        opt = torch.optim.Adam(self.model.head.parameters(), lr=self.lr)
        self.model.train()
        Xt, yt = torch.tensor(Xm), torch.tensor(ym)
        for _ in range(steps):
            b = self.rng.randint(0, len(ym), min(64, len(ym)))
            self.model.eval()  # keep BN statistics frozen
            loss = lossf(self.model(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()


class Finetune(NeuralLearner):
    name = "Finetune"

    def fit_stage(self, X, y, new):
        self.seen = sorted(set(self.seen) | set(new))
        lossf = make_loss(self.loss_kind, class_counts(y), self.seen)
        opt = self._opt(); self.model.train()
        Xt, yt = torch.tensor(X), torch.tensor(y)
        for _ in range(self._steps(len(y))):
            b = self._batch(len(y))
            loss = lossf(self.model(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()


class Joint(Finetune):
    """Upper bound: one stage with all classes (call fit_stage once with all data)."""
    name = "Joint"


class Cumulative(NeuralLearner):
    """Upper bound: keeps ALL past data (unbounded memory) and continues training."""
    name = "Cumulative"

    def fit_stage(self, X, y, new):
        self.seen = sorted(set(self.seen) | set(new))
        self.Xall = X if not hasattr(self, "Xall") else np.vstack([self.Xall, X])
        self.yall = y if not hasattr(self, "yall") else np.concatenate([self.yall, y])
        lossf = make_loss(self.loss_kind, class_counts(self.yall), self.seen)
        opt = self._opt(); self.model.train()
        Xt, yt = torch.tensor(self.Xall), torch.tensor(self.yall)
        for _ in range(self._steps(len(y))):
            b = self._batch(len(self.yall))
            loss = lossf(self.model(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()


class ER(NeuralLearner):
    """Experience replay (Chaudhry et al. 2019). balanced=True -> class-balanced memory."""
    name = "ER"
    uses_memory = True

    def __init__(self, *a, balanced=False, ace=False, bft=False, **k):
        super().__init__(*a, **k)
        self.balanced, self.ace, self.bft = balanced, ace, bft
        self.buffer = ClassBalancedBuffer(self.mem, self.rng) if balanced else ReservoirBuffer(self.mem, self.rng)
        self.name = ("ER-ACE" if ace else "ER") + ("-CB" if balanced else "") + ("-BFT" if bft else "")

    def fit_stage(self, X, y, new):
        old = list(self.seen)
        self.seen = sorted(set(self.seen) | set(new))
        has_mem = len(self.buffer) > 0
        ym = self.buffer.y if has_mem else np.zeros(0, int)
        counts = class_counts(np.concatenate([y, ym]))
        lossf = make_loss(self.loss_kind, counts, self.seen)
        opt = self._opt(); self.model.train()
        Xt, yt = torch.tensor(X), torch.tensor(y)
        if has_mem:
            Xb, yb = torch.tensor(self.buffer.X), torch.tensor(self.buffer.y)
        for _ in range(self._steps(len(y))):
            b = self._batch(len(y))
            if self.ace and has_mem:
                # ER-ACE (Caccia et al. 2022): incoming batch only competes among current classes
                loss = lossf(self.model(Xt[b]), yt[b], restrict=sorted(set(new)))
            else:
                loss = lossf(self.model(Xt[b]), yt[b])
            if has_mem:
                r = self._batch(len(ym))
                loss = loss + lossf(self.model(Xb[r]), yb[r])
            opt.zero_grad(); loss.backward(); opt.step()
        self.buffer.add(X, y)
        if self.bft and len(self.seen) > 1:
            # balanced fine-tuning of the classifier head on the class-balanced memory
            # (EEIL, Castro et al. 2018): removes the recency bias towards the newest class
            Xb, yb = torch.tensor(self.buffer.X), torch.tensor(self.buffer.y)
            lossb = make_loss("wce", class_counts(self.buffer.y), self.seen)
            opth = torch.optim.Adam(self.model.head.parameters(), lr=self.lr)
            self.model.eval()
            for _ in range(200):
                r = self._batch(len(yb))
                l = lossb(self.model(Xb[r]), yb[r])
                opth.zero_grad(); l.backward(); opth.step()


class DERpp(NeuralLearner):
    """DER++ (Buzzega et al. 2020): replay labels + stored logits."""
    name = "DER++"
    uses_memory = True

    def __init__(self, *a, alpha=0.3, beta=1.0, **k):
        super().__init__(*a, **k)
        self.alpha, self.beta = alpha, beta
        self.buffer = ReservoirBuffer(self.mem, self.rng)

    def fit_stage(self, X, y, new):
        self.seen = sorted(set(self.seen) | set(new))
        has_mem = len(self.buffer) > 0
        counts = class_counts(np.concatenate([y, self.buffer.y]))
        lossf = make_loss(self.loss_kind, counts, self.seen)
        opt = self._opt(); self.model.train()
        Xt, yt = torch.tensor(X), torch.tensor(y)
        if has_mem:
            Xb, yb, Lb = map(torch.tensor, (self.buffer.X, self.buffer.y, self.buffer.extra))
        for _ in range(self._steps(len(y))):
            b = self._batch(len(y))
            loss = lossf(self.model(Xt[b]), yt[b])
            if has_mem:
                r = self._batch(len(self.buffer))
                out = self.model(Xb[r])
                old = [c for c in range(N_CLS) if torch.isfinite(Lb[r][0, c])]
                loss = loss + self.alpha * F.mse_loss(out[:, old], Lb[r][:, old])
                r2 = self._batch(len(self.buffer))
                loss = loss + self.beta * lossf(self.model(Xb[r2]), yb[r2])
            opt.zero_grad(); loss.backward(); opt.step()
        self.model.eval()
        with torch.no_grad():
            lg = self.model(torch.tensor(X)).numpy()
        lg[:, [c for c in range(N_CLS) if c not in self.seen]] = np.nan
        lg = np.where(np.isnan(lg), -np.inf, lg).astype(np.float32)
        self.buffer.add(X, y, extra=lg)


class LwF(NeuralLearner):
    """Learning without Forgetting (Li & Hoiem 2017): distil old-class outputs, no memory."""
    name = "LwF"

    def __init__(self, *a, T=2.0, lam=1.0, **k):
        super().__init__(*a, **k)
        self.T, self.lam, self.old_model = T, lam, None

    def fit_stage(self, X, y, new):
        old = list(self.seen)
        self.seen = sorted(set(self.seen) | set(new))
        lossf = make_loss(self.loss_kind, class_counts(y), self.seen)
        opt = self._opt(); self.model.train()
        Xt, yt = torch.tensor(X), torch.tensor(y)
        for _ in range(self._steps(len(y))):
            b = self._batch(len(y))
            out = self.model(Xt[b])
            loss = lossf(out, yt[b])
            if self.old_model is not None and old:
                with torch.no_grad():
                    t = self.old_model(Xt[b])[:, old]
                loss = loss + self.lam * self.T ** 2 * F.kl_div(
                    F.log_softmax(out[:, old] / self.T, 1), F.softmax(t / self.T, 1), reduction="batchmean")
            opt.zero_grad(); loss.backward(); opt.step()
        self.old_model = copy.deepcopy(self.model).eval()


class EWC(NeuralLearner):
    """Online EWC (Schwarz et al. 2018) - parameter regularisation, no memory."""
    name = "EWC"

    def __init__(self, *a, lam=100.0, gamma=1.0, **k):
        super().__init__(*a, **k)
        self.lam, self.gamma, self.F, self.theta = lam, gamma, None, None

    def fit_stage(self, X, y, new):
        self.seen = sorted(set(self.seen) | set(new))
        lossf = make_loss(self.loss_kind, class_counts(y), self.seen)
        opt = self._opt(); self.model.train()
        Xt, yt = torch.tensor(X), torch.tensor(y)
        for _ in range(self._steps(len(y))):
            b = self._batch(len(y))
            loss = lossf(self.model(Xt[b]), yt[b])
            if self.F is not None:
                pen = sum((f * (p - t) ** 2).sum() for p, f, t in zip(self.model.parameters(), self.F, self.theta))
                loss = loss + self.lam / 2 * pen
            opt.zero_grad(); loss.backward(); opt.step()
        # fisher on current stage
        self.model.eval()
        fis = [torch.zeros_like(p) for p in self.model.parameters()]
        idx = self.rng.choice(len(y), min(len(y), 300), replace=False)
        for i in idx:
            self.model.zero_grad()
            lp = F.log_softmax(_mask(self.model(Xt[i:i + 1]), self.seen), 1)[0, yt[i]]
            lp.backward()
            for f, p in zip(fis, self.model.parameters()):
                f += p.grad.detach() ** 2 / len(idx)
        self.F = fis if self.F is None else [self.gamma * a + b for a, b in zip(self.F, fis)]
        self.theta = [p.detach().clone() for p in self.model.parameters()]


class ICaRL(NeuralLearner):
    """iCaRL (Rebuffi et al. 2017): herding exemplars, distillation, nearest-mean-of-exemplars."""
    name = "iCaRL"
    uses_memory = True

    def __init__(self, *a, T=2.0, **k):
        super().__init__(*a, **k)
        self.T = T
        self.exX, self.exy = None, np.zeros(0, int)
        self.old_model = None

    def _emb(self, X):
        self.model.eval()
        with torch.no_grad():
            e = self.model.features(torch.tensor(X))
        return F.normalize(e, dim=1).numpy()

    def fit_stage(self, X, y, new):
        old = list(self.seen)
        self.seen = sorted(set(self.seen) | set(new))
        Xa = X if self.exX is None else np.vstack([X, self.exX])
        ya = y if self.exX is None else np.concatenate([y, self.exy])
        lossf = make_loss(self.loss_kind, class_counts(ya), self.seen)
        opt = self._opt(); self.model.train()
        Xt, yt = torch.tensor(Xa), torch.tensor(ya)
        for _ in range(self._steps(len(y))):
            b = self._batch(len(ya))
            out = self.model(Xt[b])
            loss = lossf(out, yt[b])
            if self.old_model is not None and old:
                with torch.no_grad():
                    t = self.old_model(Xt[b])[:, old]
                loss = loss + self.T ** 2 * F.kl_div(F.log_softmax(out[:, old] / self.T, 1),
                                                     F.softmax(t / self.T, 1), reduction="batchmean")
            opt.zero_grad(); loss.backward(); opt.step()
        self.old_model = copy.deepcopy(self.model).eval()
        # herding: rebuild exemplar sets with quota mem // n_seen per class
        q = max(1, self.mem // len(self.seen))
        exX, exy = [], []
        for c in self.seen:
            Xc = Xa[ya == c]
            E = self._emb(Xc)
            mu = E.mean(0)
            chosen, acc = [], np.zeros_like(mu)
            for k in range(min(q, len(Xc))):
                d = np.linalg.norm(mu - (acc + E) / (k + 1), axis=1)
                d[chosen] = np.inf
                j = int(d.argmin()); chosen.append(j); acc += E[j]
            exX.append(Xc[chosen]); exy.append(np.full(len(chosen), c))
        self.exX, self.exy = np.vstack(exX), np.concatenate(exy)
        self._means()

    def _means(self):
        E = self._emb(self.exX)
        self.means = np.zeros((N_CLS, E.shape[1]))
        for c in self.seen:
            m = E[self.exy == c].mean(0)
            self.means[c] = m / (np.linalg.norm(m) + 1e-12)

    def predict(self, X):
        E = self._emb(X)
        d = ((E[:, None, :] - self.means[None]) ** 2).sum(-1)
        d[:, [c for c in range(N_CLS) if c not in self.seen]] = np.inf
        return d.argmin(1)

    def calibrate(self, Xc, yc, steps=0):
        if len(yc):
            self.exX = np.vstack([self.exX, Xc]); self.exy = np.concatenate([self.exy, yc])
            self._means()


class GDumb(NeuralLearner):
    """GDumb (Prabhu et al. 2020): class-balanced greedy memory, retrain from scratch on it."""
    name = "GDumb"
    uses_memory = True

    def __init__(self, d_in, *a, **k):
        super().__init__(d_in, *a, **k)
        self.d_in = d_in
        self.buffer = ClassBalancedBuffer(self.mem, self.rng)

    def _retrain(self, X, y):
        torch.manual_seed(self.seed)
        self.model = MLP(self.d_in, self.model.head.in_features)
        lossf = make_loss(self.loss_kind, class_counts(y), self.seen)
        opt = self._opt(); self.model.train()
        Xt, yt = torch.tensor(X), torch.tensor(y)
        for _ in range(max(self.min_steps * 2, int(np.ceil(len(y) / self.batch)) * self.epochs * 2)):
            b = self._batch(len(y))
            loss = lossf(self.model(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()

    def fit_stage(self, X, y, new):
        self.seen = sorted(set(self.seen) | set(new))
        self.buffer.add(X, y)
        self._retrain(self.buffer.X, self.buffer.y)

    def calibrate(self, Xc, yc, steps=0):
        if len(yc):
            self._retrain(np.vstack([self.buffer.X, Xc]), np.concatenate([self.buffer.y, yc]))


# ---------------------------------------------------------------- non-neural strategies
class SLDA:
    """Streaming Linear Discriminant Analysis (Hayes & Kanan 2020) on the engineered features.
    Keeps per-class running means and one shared running covariance; exact incremental update,
    no stored samples, no gradient interference -> no forgetting by construction.
    Equal class priors (imbalance-robust)."""
    name = "SLDA"
    uses_memory = False

    def __init__(self, d_in, seed=0, shrink=1e-2, **k):
        self.d = d_in
        self.mu = np.zeros((N_CLS, d_in)); self.n = np.zeros(N_CLS)
        self.S = np.zeros((d_in, d_in)); self.N = 0
        self.shrink = shrink
        self.seen = []

    def _update(self, X, y):
        X = X.astype(np.float64)
        for x, c in zip(X, y):  # Welford-style streaming update
            dlt = x - self.mu[c]
            if self.N > 0:
                self.S = (self.N * self.S + (self.N / (self.N + 1)) * np.outer(dlt, dlt)) / (self.N + 1)
            self.mu[c] += dlt / (self.n[c] + 1)
            self.n[c] += 1; self.N += 1

    def fit_stage(self, X, y, new):
        self.seen = sorted(set(self.seen) | set(new))
        self._update(X, y)
        self._solve()

    def _solve(self):
        P = np.linalg.inv((1 - self.shrink) * self.S + self.shrink * np.eye(self.d))
        self.W = self.mu @ P
        self.b = -0.5 * np.einsum("ij,ij->i", self.W, self.mu)

    def predict(self, X):
        s = X @ self.W.T + self.b
        s[:, [c for c in range(N_CLS) if c not in self.seen]] = -np.inf
        return s.argmax(1)

    def calibrate(self, Xc, yc, steps=0):
        if len(yc):
            self._update(Xc, yc); self._solve()


class ReplayTrees:
    """Proposed 'replay-tree' learner: a gradient-boosted tree ensemble (LightGBM) retrained at
    every stage on a class-balanced replay memory of `mem` samples + the current stage data
    (GDumb principle with the learner that is strongest on ESPset tabular features).
    Imbalance: class-balanced sample weights."""
    name = "Replay-LGBM"
    uses_memory = True

    def __init__(self, d_in, seed=0, mem=200, n_estimators=300, class_weight=True, **k):
        self.seed, self.mem, self.cw = seed, mem, class_weight
        self.rng = np.random.RandomState(seed)
        self.buffer = ClassBalancedBuffer(mem, self.rng)
        self.n_estimators = n_estimators
        self.seen = []

    def _fit(self, X, y):
        import lightgbm as lgb
        cnt = class_counts(y)
        w = (cnt.sum() / (cnt > 0).sum()) / np.maximum(cnt, 1)
        if not self.cw:
            w = np.ones_like(w)
        self.clf = lgb.LGBMClassifier(n_estimators=self.n_estimators, learning_rate=0.05, num_leaves=15,
                                      min_child_samples=5, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.8, reg_lambda=1.0, random_state=self.seed,
                                      n_jobs=1, verbose=-1)
        self.clf.fit(X, y, sample_weight=w[y])

    def fit_stage(self, X, y, new):
        self.seen = sorted(set(self.seen) | set(new))
        Xa = X if len(self.buffer) == 0 else np.vstack([self.buffer.X, X])
        ya = y if len(self.buffer) == 0 else np.concatenate([self.buffer.y, y])
        self._fit(Xa, ya)
        self.buffer.add(X, y)

    def predict(self, X):
        if len(self.seen) == 1:
            return np.full(len(X), self.seen[0])
        return self.clf.predict(X)

    def calibrate(self, Xc, yc, steps=0):
        if len(yc):
            self._fit(np.vstack([self.buffer.X, Xc]), np.concatenate([self.buffer.y, yc]))


class JointTrees(ReplayTrees):
    """Non-incremental reference: LightGBM on all training data at once (classical paradigm)."""
    name = "Joint-LGBM"

    def fit_stage(self, X, y, new):
        self.seen = sorted(set(self.seen) | set(new))
        self.Xtr, self.ytr = X, y
        self._fit(X, y)

    def calibrate(self, Xc, yc, steps=0):
        if len(yc):  # joint learner keeps all training data, so it refits on train + calibration
            self._fit(np.vstack([self.Xtr, Xc]), np.concatenate([self.ytr, yc]))


def build(method, d_in, seed=0, **kw):
    table = {
        "Finetune": lambda: Finetune(d_in, seed, **kw),
        "Joint": lambda: Joint(d_in, seed, **kw),
        "Cumulative": lambda: Cumulative(d_in, seed, **kw),
        "ER": lambda: ER(d_in, seed, **kw),
        "ER-CB": lambda: ER(d_in, seed, balanced=True, **kw),
        "ER-ACE": lambda: ER(d_in, seed, ace=True, **kw),
        "ER-ACE-CB": lambda: ER(d_in, seed, ace=True, balanced=True, **kw),
        "ER-CB-BFT": lambda: ER(d_in, seed, balanced=True, bft=True, **kw),
        "DER++": lambda: DERpp(d_in, seed, **kw),
        "LwF": lambda: LwF(d_in, seed, **kw),
        "EWC": lambda: EWC(d_in, seed, **kw),
        "iCaRL": lambda: ICaRL(d_in, seed, **kw),
        "GDumb": lambda: GDumb(d_in, seed, **kw),
        "SLDA": lambda: SLDA(d_in, seed, **kw),
        "Replay-LGBM": lambda: ReplayTrees(d_in, seed, mem=kw.get("mem", 200), class_weight=kw.get("class_weight", True)),
        "Joint-LGBM": lambda: JointTrees(d_in, seed, mem=kw.get("mem", 200), class_weight=kw.get("class_weight", True)),
    }
    return table[method]()


JOINT_METHODS = {"Joint", "Joint-LGBM"}
