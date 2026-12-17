"""Five-fold cross-validated evaluation on the UCI digits (all 5,620 samples)."""
import numpy as np
import pandas as pd

import ext_common as ec

N_REP = 5
LEVELS = [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2), ("gaussian", 0.3),
          ("saltpepper", 0.1), ("saltpepper", 0.2)]


def stratified_folds(y, n_folds=5, seed=0):
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds


def build_methods(Xtr, ytr):
    methods = {"Raw (64D)": lambda X: X}
    p30 = ec.PCA(30).fit(Xtr)
    methods["PCA-30"] = p30.transform
    p95 = ec.PCA(0.95).fit(Xtr)
    methods[f"PCA-95% ({p95.n_components_})"] = p95.transform
    lda = ec.LDA().fit(Xtr, ytr)
    methods["LDA-9"] = lda.transform
    lda2 = ec.LDA().fit(p30.transform(Xtr), ytr)
    methods["PCA-30+LDA-9"] = lambda X: lda2.transform(p30.transform(X))
    return methods


def main():
    Xtr0, ytr0, Xte0, yte0 = ec.load_uci()
    X = np.vstack([Xtr0, Xte0])
    y = np.concatenate([ytr0, yte0])
    folds = stratified_folds(y)
    rows = []
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        methods = build_methods(X[tr], y[tr])
        seeds = np.random.default_rng(100 + f).integers(0, 2**31 - 1, size=(len(LEVELS), N_REP))
        for noise, level in LEVELS:
            for rep in range(1 if level == 0 else N_REP):
                rng = np.random.default_rng(int(seeds[LEVELS.index((noise, level)), rep]))
                Xn = X[te] if level == 0 else ec.NOISE[noise](X[te], level, rng)
                for name, proj in methods.items():
                    acc = ec.knn_accuracy_multi(proj(X[tr]), y[tr], proj(Xn), y[te], ks=(1,))[1]
                    rows.append({"fold": f, "noise": noise, "level": level, "repeat": rep,
                                 "method": name, "acc_1nn": acc})
        print("fold", f, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "cv_accuracy.csv", index=False)
    per_fold = df.groupby(["fold", "noise", "level", "method"]).acc_1nn.mean().reset_index()
    agg = per_fold.groupby(["noise", "level", "method"]).acc_1nn.agg(["mean", "std"]).reset_index()
    agg.to_csv(ec.RESULTS / "cv_accuracy_summary.csv", index=False)
    piv = agg.pivot_table(index="level", columns="method", values="mean")
    print((piv * 100).round(2).to_string())


if __name__ == "__main__":
    main()
