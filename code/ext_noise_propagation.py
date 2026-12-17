"""Noise propagation through the LDA discriminants.

For each discriminant w_k (unit norm) we report the between-class and
within-class scatter, the Fisher ratio J_k, and the Fisher ratio after
additive noise of variance sigma^2,
    J_k(sigma) = w^T Sb w / (w^T Sw w + sigma^2 ||w||^2).
"""
import numpy as np
import pandas as pd

import ext_common as ec


def main():
    Xtr, ytr, Xte, yte = ec.load_uci()
    lda = ec.LDA().fit(Xtr, ytr)
    rows = []
    for k, w in enumerate(lda.components_):
        w = w / np.linalg.norm(w)
        sb = float(w @ lda.Sb_ @ w)
        sw = float(w @ lda.Sw_ @ w)
        for sigma in [0.0, 0.1, 0.2, 0.3]:
            j = sb / (sw + sigma ** 2)
            rows.append({"discriminant": k + 1, "sigma": sigma,
                         "sb": sb, "sw": sw, "fisher_ratio": j})
    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "noise_propagation.csv", index=False)
    print(df.pivot(index="discriminant", columns="sigma", values="fisher_ratio").round(3).to_string())
    base = df[df.sigma == 0].set_index("discriminant").fisher_ratio
    for sigma in [0.1, 0.2, 0.3]:
        cur = df[df.sigma == sigma].set_index("discriminant").fisher_ratio
        print(f"sigma={sigma}: retained Fisher ratio (mean over k) = {(cur / base).mean():.3f}")


if __name__ == "__main__":
    main()
