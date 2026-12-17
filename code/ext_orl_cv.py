"""Five-fold cross-validation on ORL faces (2 images per subject per test fold)."""
import numpy as np
import pandas as pd

import ext_common as ec

N_REP = 5
LEVELS = [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2), ("saltpepper", 0.2)]


def main():
    X, y = ec.load_orl()
    rng = np.random.default_rng(5)
    folds = np.zeros(len(y), dtype=int)
    for s in range(40):
        idx = np.where(y == s)[0]
        rng.shuffle(idx)
        folds[idx] = np.arange(10) % 5
    rows = []
    for f in range(5):
        tr, te = folds != f, folds == f
        pca = ec.PCA(100).fit(X[tr])
        Ztr = pca.transform(X[tr])
        lda = ec.LDA(reg=1.0).fit(Ztr, y[tr])
        methods = {
            "Raw": lambda Z: Z,
            "PCA-100": lambda Z, p=pca: p.transform(Z),
            "PCA-100+LDA-39": lambda Z, p=pca, l=lda: l.transform(p.transform(Z)),
        }
        seeds = np.random.default_rng(50 + f).integers(0, 2 ** 31 - 1, size=(len(LEVELS), N_REP))
        for noise, level in LEVELS:
            for rep in range(1 if level == 0 else N_REP):
                r = np.random.default_rng(int(seeds[LEVELS.index((noise, level)), rep]))
                Xn = X[te] if level == 0 else ec.NOISE[noise](X[te], level, r)
                for m, proj in methods.items():
                    acc = ec.knn_accuracy_multi(proj(X[tr]), y[tr], proj(Xn), y[te], ks=(1,))[1]
                    rows.append({"fold": f, "noise": noise, "level": level, "repeat": rep, "method": m, "acc": acc})
        print("fold", f, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "orl_cv.csv", index=False)
    per_fold = df.groupby(["fold", "noise", "level", "method"]).acc.mean().reset_index()
    agg = per_fold.groupby(["noise", "level", "method"]).acc.agg(["mean", "std"]).reset_index()
    agg.to_csv(ec.RESULTS / "orl_cv_summary.csv", index=False)
    print((agg.pivot_table(index=["noise", "level"], columns="method", values="mean") * 100).round(2).to_string())
    print((agg.pivot_table(index=["noise", "level"], columns="method", values="std") * 100).round(2).to_string())


if __name__ == "__main__":
    main()
