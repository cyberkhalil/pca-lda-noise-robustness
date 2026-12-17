"""MNIST (28x28 digits) with balanced subsets: does the 8x8 conclusion scale?"""
import numpy as np
import pandas as pd

import ext_common as ec

N_REP = 5
LEVELS = [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2), ("gaussian", 0.3),
          ("gaussian", 0.4), ("gaussian", 0.5), ("saltpepper", 0.1), ("saltpepper", 0.2),
          ("saltpepper", 0.3)]


def main():
    Xtr, ytr, Xte, yte = ec.load_mnist(n_train=10000, n_test=2000)
    print("MNIST", Xtr.shape, Xte.shape, flush=True)
    methods = {"Raw (784D)": lambda X: X}
    p100 = ec.PCA(100).fit(Xtr)
    for m in [50, 100, 200]:
        p = ec.PCA(m).fit(Xtr)
        methods[f"PCA-{m}"] = (lambda X, p=p: p.transform(X))
    p95 = ec.PCA(0.95).fit(Xtr)
    methods[f"PCA-95% ({p95.n_components_})"] = p95.transform
    lda = ec.LDA().fit(Xtr, ytr)
    methods["LDA-9"] = lda.transform
    lda2 = ec.LDA().fit(p100.transform(Xtr), ytr)
    methods["PCA-100+LDA-9"] = lambda X: lda2.transform(p100.transform(X))
    print("methods", list(methods), flush=True)

    rows = []
    seeds = np.random.default_rng(21).integers(0, 2**31 - 1, size=(len(LEVELS), N_REP))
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
    df.to_csv(ec.RESULTS / "mnist_accuracy.csv", index=False)
    agg = df.groupby(["noise", "level", "method"]).acc_1nn.agg(["mean", "std"]).reset_index()
    agg.to_csv(ec.RESULTS / "mnist_accuracy_summary.csv", index=False)
    print((agg.pivot_table(index="level", columns="method", values="mean") * 100).round(2).to_string())


if __name__ == "__main__":
    main()
