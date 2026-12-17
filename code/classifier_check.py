"""Supplementary check: is the LDA deficit caused by the 1-NN classifier?

Compares 1-NN with a nearest-class-mean (NCM) classifier in each projected
space, for clean data and two Gaussian-noise levels plus salt-and-pepper 0.2.
Output: results/classifier_check.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import experiment as ex

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def ncm_accuracy(Ztr, ytr, Zte, yte):
    classes = np.unique(ytr)
    means = np.stack([Ztr[ytr == c].mean(axis=0) for c in classes])
    d2 = ((Zte[:, None, :] - means[None, :, :]) ** 2).sum(-1)
    pred = classes[d2.argmin(1)]
    return float((pred == yte).mean())


def main():
    Xtr, ytr, Xte, yte = ex.load_optdigits()
    pca = ex.PCA(30).fit(Xtr)
    lda = ex.LDA().fit(Xtr, ytr)
    methods = {"Raw (64D)": lambda X: X, "PCA-30": pca.transform, "LDA-9": lda.transform}
    rows = []
    settings = [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2), ("gaussian", 0.3),
                ("saltpepper", 0.2)]
    for noise, level in settings:
        accs = {name: [] for name in methods}
        ncm = {name: [] for name in methods}
        n_rep = 1 if noise == "clean" else 10
        for rep in range(n_rep):
            rng = np.random.default_rng(2026 + rep)
            if noise == "clean":
                Xn = Xte
            elif noise == "gaussian":
                Xn = ex.gaussian_noise(Xte, level, rng)
            else:
                Xn = ex.salt_pepper_noise(Xte, level, rng)
            for name, proj in methods.items():
                Ztr, Zte = proj(Xtr), proj(Xn)
                acc, _, _ = ex.knn_accuracy_multi(Ztr, ytr, Zte, yte, ks=(1,))
                accs[name].append(acc[1])
                ncm[name].append(ncm_accuracy(Ztr, ytr, Zte, yte))
        for name in methods:
            rows.append({"noise": noise, "level": level, "method": name,
                         "1nn": float(np.mean(accs[name])), "ncm": float(np.mean(ncm[name]))})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "classifier_check.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
