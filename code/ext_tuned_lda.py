"""LDA with shrinkage selected by inner cross-validation.

For every dataset the shrinkage parameter is chosen by stratified k-fold CV on
the *clean training set* (the only information available without seeing test
noise), and the selected model is then evaluated on exactly the same noise
realisations as the main experiments.
"""
import numpy as np
import pandas as pd

import ext_common as ec
import experiment as base

REG_GRID = [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
N_REP = 10


def stratified_folds(y, n_folds=5, seed=0):
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds


def select_reg(X, y, n_folds=5, seed=0):
    """Return the shrinkage value with the best CV 1-NN accuracy."""
    folds = stratified_folds(y, n_folds, seed)
    scores = {reg: [] for reg in REG_GRID}
    for f in range(n_folds):
        tr, te = folds != f, folds == f
        for reg in REG_GRID:
            lda = ec.LDA(reg=reg).fit(X[tr], y[tr])
            acc = ec.knn_accuracy_multi(lda.transform(X[tr]), y[tr], lda.transform(X[te]), y[te], ks=(1,))[1]
            scores[reg].append(acc)
    means = {reg: float(np.mean(v)) for reg, v in scores.items()}
    best = max(means, key=means.get)
    return best, means


def uci():
    Xtr, ytr, Xte, yte = ec.load_uci()
    p30 = ec.PCA(30).fit(Xtr)
    Ztr = p30.transform(Xtr)
    reg_raw, means_raw = select_reg(Xtr, ytr, seed=0)
    reg_pca, means_pca = select_reg(Ztr, ytr, seed=0)
    print("UCI best reg raw:", reg_raw, {k: round(v, 4) for k, v in means_raw.items()})
    print("UCI best reg PCA-30:", reg_pca, {k: round(v, 4) for k, v in means_pca.items()})

    lda = ec.LDA(reg=reg_raw).fit(Xtr, ytr)
    lda2 = ec.LDA(reg=reg_pca).fit(Ztr, ytr)

    rows = []
    rng_master = np.random.default_rng(42)
    for noise_name, (noise_fn, levels) in base.NOISE_MODELS.items():
        seeds = rng_master.integers(0, 2 ** 31 - 1, size=(len(levels), N_REP))
        for li, level in enumerate(levels):
            for rep in range(N_REP if level > 0 else 1):
                rng = np.random.default_rng(int(seeds[li, rep]))
                Xn = noise_fn(Xte, level, rng) if level > 0 else Xte.copy()
                rows.append({"dataset": "UCI-8x8", "noise": noise_name, "level": level, "repeat": rep,
                             "method": "LDA-9 (CV-tuned)", "acc_1nn": ec.knn_accuracy_multi(
                                 lda.transform(Xtr), ytr, lda.transform(Xn), yte, ks=(1,))[1]})
                rows.append({"dataset": "UCI-8x8", "noise": noise_name, "level": level, "repeat": rep,
                             "method": "PCA-30+LDA-9 (CV-tuned)", "acc_1nn": ec.knn_accuracy_multi(
                                 lda2.transform(Ztr), ytr, lda2.transform(p30.transform(Xn)), yte, ks=(1,))[1]})
        print("UCI", noise_name, "done", flush=True)
    return rows, {"dataset": "UCI-8x8", "reg_raw": reg_raw, "reg_pca": reg_pca}


def orl():
    X, y = ec.load_orl()
    tr = np.concatenate([np.where(y == s)[0][:5] for s in range(40)])
    te = np.concatenate([np.where(y == s)[0][5:] for s in range(40)])
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    pca = ec.PCA(100).fit(Xtr)
    Ztr = pca.transform(Xtr)
    reg, means = select_reg(Ztr, ytr, seed=0)
    print("ORL best reg:", reg, {k: round(v, 4) for k, v in means.items()})
    lda = ec.LDA(reg=reg).fit(Ztr, ytr)
    rows = []
    levels = [("clean", 0.0), ("gaussian", 0.05), ("gaussian", 0.1), ("gaussian", 0.15), ("gaussian", 0.2),
              ("saltpepper", 0.05), ("saltpepper", 0.1), ("saltpepper", 0.2)]
    seeds = np.random.default_rng(11).integers(0, 2 ** 31 - 1, size=(len(levels), N_REP))
    for noise, level in levels:
        for rep in range(1 if level == 0 else N_REP):
            rng = np.random.default_rng(int(seeds[levels.index((noise, level)), rep]))
            Xn = Xte if level == 0 else ec.NOISE[noise](Xte, level, rng)
            rows.append({"dataset": "ORL-faces", "noise": noise, "level": level, "repeat": rep, "method": "PCA-100+LDA-39 (CV-tuned)",
                         "acc_1nn": ec.knn_accuracy_multi(lda.transform(Ztr), ytr, lda.transform(pca.transform(Xn)), yte, ks=(1,))[1]})
        print("ORL", noise, level, flush=True)
    return rows, {"dataset": "ORL-faces", "reg_raw": reg, "reg_pca": reg}


def mnist():
    Xtr, ytr, Xte, yte = ec.load_mnist(n_train=10000, n_test=2000)
    p100 = ec.PCA(100).fit(Xtr)
    Ztr = p100.transform(Xtr)
    reg_raw, means_raw = select_reg(Xtr, ytr, seed=0)
    reg_pca, means_pca = select_reg(Ztr, ytr, seed=0)
    print("MNIST best reg raw:", reg_raw, {k: round(v, 4) for k, v in means_raw.items()})
    print("MNIST best reg PCA-100:", reg_pca, {k: round(v, 4) for k, v in means_pca.items()})
    lda = ec.LDA(reg=reg_raw).fit(Xtr, ytr)
    lda2 = ec.LDA(reg=reg_pca).fit(Ztr, ytr)
    rows = []
    levels = [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2), ("gaussian", 0.3), ("gaussian", 0.4),
              ("gaussian", 0.5), ("saltpepper", 0.1), ("saltpepper", 0.2), ("saltpepper", 0.3)]
    n_rep = 5
    seeds = np.random.default_rng(21).integers(0, 2 ** 31 - 1, size=(len(levels), n_rep))
    for noise, level in levels:
        for rep in range(1 if level == 0 else n_rep):
            rng = np.random.default_rng(int(seeds[levels.index((noise, level)), rep]))
            Xn = Xte if level == 0 else ec.NOISE[noise](Xte, level, rng)
            rows.append({"dataset": "MNIST-28x28", "noise": noise, "level": level, "repeat": rep, "method": "LDA-9 (CV-tuned)",
                         "acc_1nn": ec.knn_accuracy_multi(lda.transform(Xtr), ytr, lda.transform(Xn), yte, ks=(1,))[1]})
            rows.append({"dataset": "MNIST-28x28", "noise": noise, "level": level, "repeat": rep, "method": "PCA-100+LDA-9 (CV-tuned)",
                         "acc_1nn": ec.knn_accuracy_multi(lda2.transform(Ztr), ytr, lda2.transform(p100.transform(Xn)), yte, ks=(1,))[1]})
        print("MNIST", noise, level, flush=True)
    return rows, {"dataset": "MNIST-28x28", "reg_raw": reg_raw, "reg_pca": reg_pca}


def main():
    rows, info = [], []
    r, i = uci(); rows += r; info.append(i)
    r, i = orl(); rows += r; info.append(i)
    r, i = mnist(); rows += r; info.append(i)
    pd.DataFrame(rows).to_csv(ec.RESULTS / "tuned_lda.csv", index=False)
    pd.DataFrame(info).to_csv(ec.RESULTS / "tuned_lda_selected_reg.csv", index=False)
    print(pd.DataFrame(info).to_string(index=False))


if __name__ == "__main__":
    main()
