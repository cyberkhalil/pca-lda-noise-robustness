"""Shared utilities for the extended experiments (MNIST, ORL faces, statistics).

Only NumPy, pandas and Pillow are used; PCA and LDA are implemented here.
"""
import gzip
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXTRA = ROOT / "data_extra"
RESULTS = ROOT / "results_ext"
RESULTS.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_uci():
    def read(path):
        arr = np.loadtxt(path, delimiter=",", dtype=np.int64)
        return arr[:, :64].astype(np.float64) / 16.0, arr[:, 64].astype(np.int64)
    return (*read(DATA / "optdigits.tra"), *read(DATA / "optdigits.tes"))


def _read_idx(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        ndim = magic & 0xFF
        dims = struct.unpack(f">{ndim}I", f.read(4 * ndim))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(dims)


def load_mnist(n_train=10000, n_test=2000, seed=0):
    Xtr = _read_idx(EXTRA / "train-images-idx3-ubyte.gz").reshape(-1, 784)
    ytr = _read_idx(EXTRA / "train-labels-idx1-ubyte.gz")
    Xte = _read_idx(EXTRA / "t10k-images-idx3-ubyte.gz").reshape(-1, 784)
    yte = _read_idx(EXTRA / "t10k-labels-idx1-ubyte.gz")
    rng = np.random.default_rng(seed)

    def balanced_subset(X, y, n):
        idx = []
        per = n // 10
        for c in range(10):
            pool = np.where(y == c)[0]
            idx.append(rng.choice(pool, size=per, replace=False))
        idx = np.concatenate(idx)
        rng.shuffle(idx)
        return X[idx].astype(np.float64) / 255.0, y[idx].astype(np.int64)

    Xtr, ytr = balanced_subset(Xtr, ytr, n_train)
    Xte, yte = balanced_subset(Xte, yte, n_test)
    return Xtr, ytr, Xte, yte


def load_orl():
    from PIL import Image
    base = EXTRA / "att_faces"
    X, y = [], []
    for s in range(1, 41):
        for i in range(1, 11):
            p = base / f"s{s}" / f"{i}.pgm"
            X.append(np.array(Image.open(p), dtype=np.float64).ravel() / 255.0)
            y.append(s - 1)
    return np.stack(X), np.array(y)


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------
class PCA:
    """PCA through the economy SVD, suitable for high-dimensional images."""

    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # economy SVD: Xc = U S Vt
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        ev = (S ** 2) / (X.shape[0] - 1)
        ratio = ev / ev.sum()
        k = self.n_components
        if isinstance(k, float):
            k = int(np.searchsorted(np.cumsum(ratio), k) + 1)
        self.n_components_ = int(min(k, len(ev)))
        self.components_ = Vt[: self.n_components_]
        self.explained_variance_ = ev
        self.explained_ratio_ = ratio
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T


class LDA:
    """Regularised LDA; only used after a PCA reduction when d is large."""

    def __init__(self, reg=1e-3, n_components=None):
        self.reg = reg
        self.n_components = n_components

    def fit(self, X, y):
        classes = np.unique(y)
        n, d = X.shape
        mean = X.mean(axis=0)
        Sw = np.zeros((d, d))
        Sb = np.zeros((d, d))
        for c in classes:
            Xc = X[y == c]
            mu = Xc.mean(axis=0)
            diff = Xc - mu
            Sw += diff.T @ diff
            delta = (mu - mean).reshape(-1, 1)
            Sb += Xc.shape[0] * (delta @ delta.T)
        Sw /= n
        Sb /= n
        Sw_reg = Sw + self.reg * np.trace(Sw) / d * np.eye(d)
        w_mat = np.linalg.inv(Sw_reg) @ Sb
        eigvals, eigvecs = np.linalg.eig(w_mat)
        eigvals, eigvecs = np.real(eigvals), np.real(eigvecs)
        order = np.argsort(eigvals)[::-1]
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]
        k = len(classes) - 1 if self.n_components is None else min(self.n_components, len(classes) - 1)
        k = min(k, d)
        vecs = eigvecs[:, :k].T
        self.components_ = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        self.explained_variance_ = eigvals[:k]
        self.explained_ratio_ = eigvals[:k] / eigvals[eigvals > 0].sum()
        self.mean_ = mean
        self.Sw_ = Sw
        self.Sb_ = Sb
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def knn_accuracy_multi(Ztr, ytr, Zte, yte, ks=(1,)):
    Ztr = np.asarray(Ztr, dtype=np.float32)
    Zte = np.asarray(Zte, dtype=np.float32)
    d2 = (
        np.sum(Zte ** 2, axis=1, keepdims=True)
        - 2.0 * (Zte @ Ztr.T)
        + np.sum(Ztr ** 2, axis=1)[None, :]
    )
    kmax = min(max(ks), len(ytr))
    idx = np.argpartition(d2, kth=kmax - 1, axis=1)[:, :kmax]
    rows = np.arange(idx.shape[0])[:, None]
    order = np.argsort(d2[rows, idx], axis=1)
    idx = idx[rows, order]
    acc = {}
    for k in ks:
        votes = ytr[idx[:, :k]]
        if k == 1:
            pred = votes[:, 0]
        else:
            pred = np.array([np.bincount(v, minlength=ytr.max() + 1).argmax() for v in votes])
        acc[k] = float(np.mean(pred == yte))
    return acc


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------
def gaussian_noise(X, sigma, rng):
    return np.clip(X + rng.normal(0, sigma, size=X.shape), 0, 1)


def salt_pepper_noise(X, density, rng):
    Y = X.copy()
    mask = rng.random(X.shape) < density
    vals = rng.random(X.shape)
    Y[mask] = np.where(vals[mask] < 0.5, 0.0, 1.0)
    return Y


NOISE = {"gaussian": gaussian_noise, "saltpepper": salt_pepper_noise}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def wilcoxon_signed_rank(x, y):
    """Exact two-sided Wilcoxon signed-rank test for n <= 20 (ties averaged)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    d = x - y
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    absd = np.abs(d)
    order = np.argsort(absd)
    ranks = np.empty(n)
    sorted_abs = absd[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_abs[j + 1] == sorted_abs[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    w_plus = ranks[d > 0].sum()
    if n <= 20:
        # exact null distribution over sign assignments of the observed ranks;
        # two-sided p = 2 * min(P(W <= w+), P(W >= w+)), capped at 1
        cnt = 1 << n
        le = ge = 0
        for mask in range(cnt):
            s = 0.0
            for k in range(n):
                if mask >> k & 1:
                    s += ranks[k]
            if s <= w_plus:
                le += 1
            if s >= w_plus:
                ge += 1
        return float(min(1.0, 2.0 * min(le, ge) / cnt))
    # normal approximation
    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    z = (abs(w_plus - mu) - 0.5) / np.sqrt(var)
    from math import erfc
    return float(erfc(z / np.sqrt(2)))


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def wilson_ci(p, n, z=1.96):
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def bootstrap_ci(values, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    boots = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
