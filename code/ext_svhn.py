"""SVHN: real-world captured digits (street view), same protocol as MNIST.

The images are genuinely acquired by a camera, so they carry real blur,
illumination and compression artefacts; on top of them we add the same
synthetic noise levels as for the other datasets.
"""
import numpy as np
import pandas as pd
import scipy.io as sio

import ext_common as ec
import ext_tuned_lda as etl

N_REP = 10
LEVELS = [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2), ("gaussian", 0.3),
          ("saltpepper", 0.1), ("saltpepper", 0.2)]


def load_svhn(n_train=10000, n_test=2000, seed=0):
    path = ec.EXTRA / "svhn"

    def read(name):
        d = sio.loadmat(path / name)
        X = d["X"].astype(np.float64)          # 32 x 32 x 3 x N
        X = X.transpose(3, 0, 1, 2)             # N x 32 x 32 x 3
        gray = X @ np.array([0.299, 0.587, 0.114])
        y = d["y"].ravel().astype(np.int64) % 10
        return gray.reshape(len(gray), -1) / 255.0, y

    Xtr, ytr = read("train_32x32.mat")
    Xte, yte = read("test_32x32.mat")
    rng = np.random.default_rng(seed)

    def balanced(X, y, n):
        per = n // 10
        idx = []
        for c in range(10):
            pool = np.where(y == c)[0]
            idx.append(rng.choice(pool, size=per, replace=False))
        idx = np.concatenate(idx)
        rng.shuffle(idx)
        return X[idx], y[idx]

    Xtr, ytr = balanced(Xtr, ytr, n_train)
    Xte, yte = balanced(Xte, yte, n_test)
    return Xtr, ytr, Xte, yte


def main():
    Xtr, ytr, Xte, yte = load_svhn()
    print("SVHN", Xtr.shape, Xte.shape, flush=True)

    pca100 = ec.PCA(100).fit(Xtr)
    pca95 = ec.PCA(0.95).fit(Xtr)
    Ztr = pca100.transform(Xtr)
    reg, means = etl.select_reg(Ztr, ytr, seed=0)
    print("selected reg:", reg, {k: round(v, 4) for k, v in means.items()}, flush=True)
    lda = ec.LDA(reg=reg).fit(Ztr, ytr)
    print("PCA-95% components:", pca95.n_components_, flush=True)

    methods = {
        "Raw (1024D)": lambda Z: Z,
        "PCA-95%": pca95.transform,
        "PCA-100": pca100.transform,
        f"LDA-9 (CV-tuned, reg={reg})": lambda Z: lda.transform(pca100.transform(Z)),
    }

    rows = []
    seeds = np.random.default_rng(31).integers(0, 2 ** 31 - 1, size=(len(LEVELS), N_REP))
    for li, (noise, level) in enumerate(LEVELS):
        for rep in range(1 if level == 0 else N_REP):
            rng = np.random.default_rng(int(seeds[li, rep]))
            Xn = Xte if level == 0 else ec.NOISE[noise](Xte, level, rng)
            for m, proj in methods.items():
                acc = ec.knn_accuracy_multi(proj(Xtr), ytr, proj(Xn), yte, ks=(1,))[1]
                rows.append({"noise": noise, "level": level, "repeat": rep, "method": m, "acc_1nn": acc})
        print(noise, level, "done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "svhn_runs.csv", index=False)
    agg = df.groupby(["noise", "level", "method"]).acc_1nn.agg(["mean", "std"]).reset_index()
    agg.to_csv(ec.RESULTS / "svhn_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print((agg.pivot_table(index=["noise", "level"], columns="method", values="mean") * 100).round(2).to_string())
    print((agg.pivot_table(index=["noise", "level"], columns="method", values="std") * 100).round(2).to_string())


if __name__ == "__main__":
    main()
