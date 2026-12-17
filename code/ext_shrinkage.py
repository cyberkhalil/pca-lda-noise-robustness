"""Regularisation sweep for LDA: does the optimal shrinkage depend on noise?"""
from pathlib import Path

import numpy as np
import pandas as pd

import ext_common as ec

REG_GRID = [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
N_REP = 10


def run_dataset(name, Xtr, ytr, Xte, yte, pca_dim, levels):
    pca = ec.PCA(pca_dim).fit(Xtr)
    Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)
    rows = []
    seeds = np.random.default_rng(7).integers(0, 2**31 - 1, size=(len(levels), N_REP))
    for reg in REG_GRID:
        lda = ec.LDA(reg=reg).fit(Ztr, ytr)
        Ptr = lda.transform(Ztr)
        for noise, level in levels:
            reps = range(1) if level == 0 else range(N_REP)
            for rep in reps:
                rng = np.random.default_rng(int(seeds[list(levels).index((noise, level)), rep]))
                Xn = Xte if level == 0 else ec.NOISE[noise](Xte, level, rng)
                acc = ec.knn_accuracy_multi(Ptr, ytr, lda.transform(pca.transform(Xn)), yte, ks=(1,))[1]
                rows.append({"dataset": name, "reg": reg, "noise": noise, "level": level,
                             "repeat": rep, "acc_1nn": acc})
        print(name, "reg", reg, "done", flush=True)
    return rows


def main():
    Xtr, ytr, Xte, yte = ec.load_uci()
    rows = run_dataset("UCI-8x8", Xtr, ytr, Xte, yte, 30,
                       [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2), ("gaussian", 0.3),
                        ("saltpepper", 0.1), ("saltpepper", 0.2)])

    Xf, yf = ec.load_orl()
    tr = np.concatenate([np.where(yf == s)[0][:5] for s in range(40)])
    te = np.concatenate([np.where(yf == s)[0][5:] for s in range(40)])
    rows += run_dataset("ORL-faces", Xf[tr], yf[tr], Xf[te], yf[te], 100,
                        [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2),
                         ("saltpepper", 0.1), ("saltpepper", 0.2)])

    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "lda_shrinkage.csv", index=False)
    agg = df.groupby(["dataset", "reg", "noise", "level"]).acc_1nn.agg(["mean", "std"]).reset_index()
    agg.to_csv(ec.RESULTS / "lda_shrinkage_summary.csv", index=False)
    print(agg.pivot_table(index=["dataset", "noise", "level"], columns="reg", values="mean").round(4).to_string())


if __name__ == "__main__":
    main()
