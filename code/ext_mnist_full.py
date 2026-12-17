"""Control experiment: train on the FULL MNIST training set (60,000 images).

The main paper uses balanced subsets (10,000). This control asks whether LDA
catches up with PCA when its covariance is estimated from six times more data.
Only the three representations that matter are evaluated, at three noise
levels, on the same 2,000-image test subset.
"""
import numpy as np
import pandas as pd

import ext_common as ec
import ext_tuned_lda as etl


class PCAFast:
    """PCA via the covariance matrix (efficient when n >> d)."""

    def __init__(self, k):
        self.k = k

    def fit(self, X):
        self.mean_ = X.mean(0)
        Xc = X - self.mean_
        cov = Xc.T @ Xc / (X.shape[0] - 1)
        ev, V = np.linalg.eigh(cov)
        order = np.argsort(ev)[::-1]
        self.ev, self.V = ev[order], V[:, order][:, :self.k]
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.V


def main():
    Xtr = ec._read_idx(ec.EXTRA / "train-images-idx3-ubyte.gz").reshape(-1, 784) / 255.0
    ytr = ec._read_idx(ec.EXTRA / "train-labels-idx1-ubyte.gz")
    _, _, Xte, yte = ec.load_mnist(n_train=10000, n_test=2000)  # same test subset as the main run
    print("full train", Xtr.shape, "test", Xte.shape, flush=True)

    pca = PCAFast(100).fit(Xtr)
    Ztr = pca.transform(Xtr)
    etl.REG_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    reg_raw, means = etl.select_reg(Xtr, ytr, n_folds=3, seed=0)
    print("full-MNIST CV-selected reg (raw):", reg_raw, {k: round(v, 4) for k, v in means.items()}, flush=True)
    lda = ec.LDA(reg=reg_raw).fit(Xtr, ytr)
    lda2 = ec.LDA(reg=0.3).fit(Ztr, ytr)
    print("models fitted", flush=True)

    rows = []
    for sigma in [0.0, 0.3, 0.5]:
        accs = {"PCA-100": [], "LDA-9": [], "PCA-100+LDA-9": []}
        for rep in range(3 if sigma else 1):
            rng = np.random.default_rng(700 + rep)
            Xn = ec.gaussian_noise(Xte, sigma, rng) if sigma else Xte
            accs["PCA-100"].append(ec.knn_accuracy_multi(Ztr, ytr, pca.transform(Xn), yte, ks=(1,))[1])
            accs["LDA-9"].append(ec.knn_accuracy_multi(lda.transform(Xtr), ytr, lda.transform(Xn), yte, ks=(1,))[1])
            accs["PCA-100+LDA-9"].append(ec.knn_accuracy_multi(lda2.transform(Ztr), ytr, lda2.transform(pca.transform(Xn)), yte, ks=(1,))[1])
        for m, v in accs.items():
            rows.append({"sigma": sigma, "method": m, "mean": float(np.mean(v)), "std": float(np.std(v))})
        print("sigma", sigma, {m: round(float(np.mean(v)), 4) for m, v in accs.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "mnist_full_train.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
