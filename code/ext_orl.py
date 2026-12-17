"""PCA vs LDA on the AT&T/ORL face database (a real biometric image set).

Protocol: the first five images of every subject are used for training and the
remaining five for testing, the standard ORL protocol.
"""
import numpy as np
import pandas as pd

import ext_common as ec

N_REP = 10
LEVELS = [("clean", 0.0), ("gaussian", 0.05), ("gaussian", 0.1), ("gaussian", 0.15),
          ("gaussian", 0.2), ("saltpepper", 0.05), ("saltpepper", 0.1), ("saltpepper", 0.2)]


def methods_dict(Xtr, ytr):
    methods = {"Raw (10304D)": lambda X: X}
    pca100 = ec.PCA(100).fit(Xtr)
    for m in [20, 50, 100]:
        p = ec.PCA(m).fit(Xtr)
        methods[f"PCA-{m}"] = (lambda X, p=p: p.transform(X))
    p95 = ec.PCA(0.95).fit(Xtr)
    methods[f"PCA-95% ({p95.n_components_})"] = p95.transform
    lda = ec.LDA().fit(pca100.transform(Xtr), ytr)
    methods["PCA-100+LDA-39"] = lambda X: lda.transform(pca100.transform(X))
    methods["LDA-39 (on PCA-100)"] = methods["PCA-100+LDA-39"]
    return methods, p95.n_components_


def main():
    X, y = ec.load_orl()
    tr = np.concatenate([np.where(y == s)[0][:5] for s in range(40)])
    te = np.concatenate([np.where(y == s)[0][5:] for s in range(40)])
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    methods, n95 = methods_dict(Xtr, ytr)
    print("train", Xtr.shape, "test", Xte.shape, "PCA-95% components", n95)

    rows = []
    seeds = np.random.default_rng(11).integers(0, 2**31 - 1, size=(len(LEVELS), N_REP))
    for noise, level in LEVELS:
        for rep in range(1 if level == 0 else N_REP):
            rng = np.random.default_rng(int(seeds[LEVELS.index((noise, level)), rep]))
            Xn = Xte if level == 0 else ec.NOISE[noise](Xte, level, rng)
            for name, proj in methods.items():
                acc = ec.knn_accuracy_multi(proj(Xtr), ytr, proj(Xn), yte, ks=(1,))[1]
                rows.append({"noise": noise, "level": level, "repeat": rep,
                             "method": name, "acc_1nn": acc})
        print("done", noise, level, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "orl_accuracy.csv", index=False)
    agg = df.groupby(["noise", "level", "method"]).acc_1nn.agg(["mean", "std"]).reset_index()
    agg.to_csv(ec.RESULTS / "orl_accuracy_summary.csv", index=False)
    piv = agg.pivot_table(index="level", columns="method", values="mean")
    print((piv * 100).round(2).to_string())


if __name__ == "__main__":
    main()
