"""Extra representation baselines: Nyström Kernel PCA, RDA and a Denoising Autoencoder.

Three additional representations that are common in the robustness literature
are added to the PCA/LDA comparison and evaluated with exactly the same
protocol as the main experiments (same noise function ``ec.NOISE``, same 1-NN
metric ``ec.knn_accuracy_multi``, same splits):

1. Kernel PCA with an RBF kernel, approximated with the Nyström method: 1000
   random landmark points, ``gamma = 1 / (d * var(X))`` and k = 30 components
   for UCI, k = 100 for MNIST and ORL.
2. Regularised Discriminant Analysis (Friedman): per-class covariance shrunk
   toward the pooled covariance (alpha) and toward a scaled identity (lambda).
   Each sample is embedded into the vector of regularised quadratic
   discriminant scores z_c(x) = (x - mu_c)' Sigma_c^-1 (x - mu_c) + log|Sigma_c|
   and 1-NN is applied in that space.  (alpha, lambda) are selected with a
   small grid searched by 5-fold CV on the *clean* training set.
3. Denoising autoencoder (PyTorch MLP): trained to map Gaussian-corrupted
   inputs (sigma = 0.2) to clean targets for 20 epochs; the bottleneck
   activations form the representation.

Only NumPy, pandas, SciPy and PyTorch are used; nothing is installed.
ORL faces have 10304 features and only 200 training images, so RDA and the
autoencoder are fitted on a PCA-100 representation there (the standard ORL
protocol used elsewhere in this project); kernel PCA works on the raw pixels.
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.linalg import solve_triangular

import ext_common as ec

SEED = 42
N_REP = 5
torch.set_num_threads(4)
DEVICE = "cpu"

LEVELS = {
    "UCI-8x8": [0.0, 0.2, 0.3],
    "MNIST-28x28": [0.0, 0.3, 0.5],
    "ORL-faces": [0.0, 0.2, 0.3],
}
KPCA_COMPONENTS = {"UCI-8x8": 30, "MNIST-28x28": 100, "ORL-faces": 100}
N_LANDMARKS = 1000

RDA_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
RDA_LAMBDAS = [1e-3, 0.05, 0.2, 0.5, 0.9]

DAE_SIGMA = 0.2
DAE_EPOCHS = 20
DAE_BATCH = 128
DAE_LR = 1e-3


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_datasets():
    data = {"UCI-8x8": ec.load_uci(),
            "MNIST-28x28": ec.load_mnist(n_train=10000, n_test=2000)}
    X, y = ec.load_orl()
    tr = np.concatenate([np.where(y == s)[0][:5] for s in range(40)])
    te = np.concatenate([np.where(y == s)[0][5:] for s in range(40)])
    data["ORL-faces"] = (X[tr], y[tr], X[te], y[te])
    return data


# ---------------------------------------------------------------------------
# 1) Nyström kernel PCA (RBF)
# ---------------------------------------------------------------------------
def _sqdist(A, B):
    d2 = (np.sum(A * A, axis=1)[:, None] + np.sum(B * B, axis=1)[None, :]
          - 2.0 * (A @ B.T))
    return np.maximum(d2, 0.0)


class NystromKPCA:
    """RBF kernel PCA approximated by the Nyström method.

    With landmarks L (m x d) and K_mm = U Lambda U', the feature map is
    Phi(x) = k(x, L) U Lambda^{-1/2}; features are centred with the training
    mean.  gamma = 1 / (d * var(X)).
    """

    def __init__(self, n_components, n_landmarks=N_LANDMARKS, seed=0):
        self.n_components = n_components
        self.n_landmarks = n_landmarks
        self.seed = seed

    def _kernel(self, X):
        return np.exp(-self.gamma_ * _sqdist(X, self.landmarks_))

    def fit(self, X):
        n, d = X.shape
        self.gamma_ = 1.0 / (d * float(X.var()))
        rng = np.random.default_rng(self.seed)
        m = min(self.n_landmarks, n)
        self.landmarks_ = X[rng.choice(n, size=m, replace=False)]
        Kmm = self._kernel(self.landmarks_)
        Kmm = (Kmm + Kmm.T) / 2.0
        Kmm += (1e-6 * np.trace(Kmm) / m) * np.eye(m)  # numerical ridge
        w, U = np.linalg.eigh(Kmm)
        order = np.argsort(w)[::-1]
        w, U = np.maximum(w[order], 0.0), U[:, order]
        k = int(min(self.n_components, m))
        keep = w[:k] > 0
        self.n_components_ = int(keep.sum())
        self._proj = U[:, :k][:, keep] / np.sqrt(w[:k][keep])
        self._mean = (self._kernel(X) @ self._proj).mean(axis=0)
        return self

    def transform(self, X):
        return self._kernel(X) @ self._proj - self._mean


# ---------------------------------------------------------------------------
# 2) Regularised Discriminant Analysis
# ---------------------------------------------------------------------------
def stratified_folds(y, n_folds=5, seed=0):
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds


class RDA:
    """Friedman's RDA used as an embedding.

    Sigma_c(alpha, lam) = (1 - lam) [ (1 - alpha) S_c + alpha S_w ]
                          + lam * tr(.) / d * I

    Each sample is mapped to the vector of regularised quadratic discriminant
    scores (one value per class), and 1-NN is applied in that space.  The
    pair (alpha, lam) is chosen by 5-fold CV 1-NN on the clean training set.
    """

    def __init__(self, alphas=RDA_ALPHAS, lambdas=RDA_LAMBDAS, n_folds=5, seed=0):
        self.alphas = list(alphas)
        self.lambdas = list(lambdas)
        self.n_folds = n_folds
        self.seed = seed

    @staticmethod
    def _stats(X, y):
        classes = np.unique(y)
        means, covs = [], []
        for c in classes:
            Xc = X[y == c]
            mu = Xc.mean(axis=0)
            D = Xc - mu
            means.append(mu)
            covs.append(D.T @ D / len(Xc))
        counts = np.array([np.sum(y == c) for c in classes], dtype=float)
        pi = counts / counts.sum()
        S_w = sum(p * S for p, S in zip(pi, covs))
        return classes, means, covs, S_w

    @staticmethod
    def _regularised(S_c, S_w, alpha, lam):
        d = S_w.shape[0]
        S = (1.0 - alpha) * S_c + alpha * S_w
        return (1.0 - lam) * S + lam * np.trace(S) / d * np.eye(d)

    @staticmethod
    def _factor(S):
        scale = float(np.trace(S)) / S.shape[0]
        jitter = 0.0
        for _ in range(8):
            try:
                return np.linalg.cholesky(S + jitter * np.eye(S.shape[0]))
            except np.linalg.LinAlgError:
                jitter = 1e-10 * scale if jitter == 0.0 else jitter * 10.0
        raise np.linalg.LinAlgError("RDA covariance is not positive definite")

    @staticmethod
    def _embed(X, means, chols):
        Z = np.empty((X.shape[0], len(means)))
        for j, (mu, L) in enumerate(zip(means, chols)):
            Y = solve_triangular(L, (X - mu).T, lower=True, check_finite=False)
            Z[:, j] = np.einsum("ij,ij->j", Y, Y) + 2.0 * np.sum(np.log(np.diag(L)))
        return Z

    def fit(self, X, y):
        grid = [(a, l) for a in self.alphas for l in self.lambdas]
        folds = stratified_folds(y, self.n_folds, self.seed)
        cv = {key: [] for key in grid}
        for f in range(self.n_folds):
            tr, va = folds != f, folds == f
            _, means, covs, S_w = self._stats(X[tr], y[tr])
            for alpha, lam in grid:
                chols = [self._factor(self._regularised(S, S_w, alpha, lam)) for S in covs]
                acc = ec.knn_accuracy_multi(
                    self._embed(X[tr], means, chols), y[tr],
                    self._embed(X[va], means, chols), y[va], ks=(1,))[1]
                cv[(alpha, lam)].append(acc)
        self.cv_scores_ = {k: float(np.mean(v)) for k, v in cv.items()}
        self.alpha_, self.lambda_ = max(self.cv_scores_, key=self.cv_scores_.get)
        _, self.means_, covs, S_w = self._stats(X, y)
        self.chols_ = [self._factor(self._regularised(S, S_w, self.alpha_, self.lambda_))
                       for S in covs]
        return self

    def transform(self, X):
        return self._embed(X, self.means_, self.chols_)


# ---------------------------------------------------------------------------
# 3) Denoising autoencoder
# ---------------------------------------------------------------------------
class DAE(nn.Module):
    """Symmetric MLP autoencoder d -> h1 -> h2 -> h1 -> d."""

    def __init__(self, d, h1, h2):
        super().__init__()
        self.enc1 = nn.Linear(d, h1)
        self.enc2 = nn.Linear(h1, h2)
        self.dec1 = nn.Linear(h2, h1)
        self.dec2 = nn.Linear(h1, d)

    def encode(self, x):
        return torch.relu(self.enc2(torch.relu(self.enc1(x))))

    def forward(self, x):
        z = self.encode(x)
        return self.dec2(torch.relu(self.dec1(z)))


def train_dae(X, h1, h2, seed=0, tag=""):
    """Train on clean targets from inputs corrupted with Gaussian noise."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    model = DAE(X.shape[1], h1, h2).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=DAE_LR)
    loss_fn = nn.MSELoss()
    n = len(Xt)
    for epoch in range(DAE_EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, DAE_BATCH):
            idx = perm[i:i + DAE_BATCH]
            xb = Xt[idx]
            noisy = torch.clamp(xb + DAE_SIGMA * torch.randn(xb.shape, generator=gen), 0.0, 1.0)
            opt.zero_grad()
            loss = loss_fn(model(noisy), xb)
            loss.backward()
            opt.step()
            total += loss.detach().item() * len(idx)
        print(f"    DAE[{tag}] epoch {epoch + 1}/{DAE_EPOCHS} mse {total / n:.5f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def encode(model, X):
    model.eval()
    out = []
    for i in range(0, len(X), 512):
        xb = torch.tensor(X[i:i + 512], dtype=torch.float32)
        out.append(model.encode(xb).numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def build_methods(name, Xtr, ytr):
    """Fit the three extra representations on the clean training data."""
    methods = {}

    kpca = NystromKPCA(KPCA_COMPONENTS[name], seed=0).fit(Xtr)
    print(f"  KPCA-RBF Nystrom: gamma={kpca.gamma_:.4g}, landmarks={len(kpca.landmarks_)}, "
          f"components={kpca.n_components_}", flush=True)
    methods["KPCA-RBF (Nyström)"] = kpca.transform

    if name == "ORL-faces":
        # 10304 features vs 200 training images: reduce before estimating
        # covariances / training the autoencoder (standard ORL protocol).
        pca100 = ec.PCA(100).fit(Xtr)
        Ztr = pca100.transform(Xtr)
        rda = RDA().fit(Ztr, ytr)
        print(f"  RDA (on PCA-100): alpha={rda.alpha_}, lambda={rda.lambda_}, "
              f"CV 1-NN={rda.cv_scores_[(rda.alpha_, rda.lambda_)]:.4f}", flush=True)
        methods["RDA (CV, PCA-100)"] = lambda X, p=pca100, r=rda: r.transform(p.transform(X))
        dae = train_dae(Ztr, h1=512, h2=128, seed=0, tag="ORL-PCA100")
        methods["DAE (PCA-100)"] = lambda X, p=pca100, m=dae: encode(m, p.transform(X))
    else:
        rda = RDA().fit(Xtr, ytr)
        print(f"  RDA: alpha={rda.alpha_}, lambda={rda.lambda_}, "
              f"CV 1-NN={rda.cv_scores_[(rda.alpha_, rda.lambda_)]:.4f}", flush=True)
        methods["RDA (CV)"] = rda.transform
        dae = train_dae(Xtr, h1=256, h2=64, seed=0, tag=name)
        methods["DAE"] = lambda X, m=dae: encode(m, X)
    return methods


def main(datasets=None):
    t_start = time.time()
    set_seed()
    data = load_datasets()
    rows = []
    for name in (datasets if datasets is not None else list(LEVELS)):
        Xtr, ytr, Xte, yte = data[name]
        print(f"\n=== {name}: train {Xtr.shape}, test {Xte.shape} ===", flush=True)
        t0 = time.time()
        methods = build_methods(name, Xtr, ytr)
        Ztr = {m: proj(Xtr) for m, proj in methods.items()}
        print(f"  representations fitted in {time.time() - t0:.1f}s", flush=True)

        levels = LEVELS[name]
        seeds = np.random.default_rng(SEED + 7).integers(
            0, 2 ** 31 - 1, size=(len(levels), N_REP))
        for li, level in enumerate(levels):
            for rep in range(1 if level == 0 else N_REP):
                rng = np.random.default_rng(int(seeds[li, rep]))
                Xn = Xte if level == 0 else ec.NOISE["gaussian"](Xte, level, rng)
                for mname, proj in methods.items():
                    acc = ec.knn_accuracy_multi(Ztr[mname], ytr, proj(Xn), yte, ks=(1,))[1]
                    rows.append({"dataset": name, "method": mname,
                                 "noise": "clean" if level == 0 else "gaussian",
                                 "level": level, "repeat": rep, "acc": acc})
            print(f"  gaussian sigma={level}: {1 if level == 0 else N_REP} repeat(s) done",
                  flush=True)

    df = pd.DataFrame(rows)
    agg = (df.groupby(["dataset", "method", "noise", "level"])["acc"]
             .agg(acc_mean="mean", acc_std="std").reset_index())
    agg["acc_std"] = agg["acc_std"].fillna(0.0)
    agg = agg[["dataset", "method", "noise", "level", "acc_mean", "acc_std"]]
    agg.to_csv(ec.RESULTS / "baselines_extra.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== baselines_extra.csv ===")
    print(agg.round(4).to_string(index=False))
    print("\n=== mean 1-NN accuracy (%) by method and noise level ===")
    piv = agg.pivot_table(index=["dataset", "noise", "level"], columns="method", values="acc_mean")
    print((piv * 100).round(2).to_string())
    print(f"\ntotal runtime {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
