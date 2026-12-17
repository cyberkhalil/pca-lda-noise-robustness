"""Decision rule derived from the noise-propagation analysis.

For a linear projection with rows w_i and additive isotropic noise sigma^2:

    J_i(sigma) = J_i / (1 + sigma^2 kappa_i),
    J_i = (w_i^T S_b w_i) / (w_i^T S_w w_i),
    kappa_i = ||w_i||^2 / (w_i^T S_w w_i).

Summing over the retained directions gives the predicted separability

    S(sigma) = sum_i J_i / (1 + sigma^2 kappa_i)

and the predicted retention rho(sigma) = S(sigma) / S(0).  Anchoring at the
measured clean accuracy a(0) (observable without noise) gives

    a_hat(sigma) = a(0) * rho(sigma)

and the decision rule is: choose the representation with the largest a_hat.
Every quantity except a(0) is computed from the training set only.

The rule is then validated against the observed 1-NN accuracies of the main
experiments (same splits, same noise levels).
"""
import numpy as np
import pandas as pd

import ext_common as ec


def direction_stats(W, X, y):
    """Fisher ratio J_i and noise amplification kappa_i of every row of W."""
    W = np.asarray(W, dtype=np.float64)
    Z = np.asarray(X, dtype=np.float64) @ W.T
    n = len(y)
    overall = Z.mean(0)
    sw = np.zeros(W.shape[0])
    sb = np.zeros(W.shape[0])
    for c in np.unique(y):
        Zc = Z[y == c]
        mu = Zc.mean(0)
        sw += ((Zc - mu) ** 2).sum(0)
        sb += Zc.shape[0] * (mu - overall) ** 2
    sw /= n
    sb /= n
    # constant directions carry neither signal nor sensitivity: set J = kappa = 0
    valid = sw > 1e-12
    J = np.zeros_like(sw)
    J[valid] = sb[valid] / sw[valid]
    kappa = np.zeros_like(sw)
    kappa[valid] = (W ** 2).sum(1)[valid] / sw[valid]
    return J, kappa


def retention(J, kappa, sigma):
    return float((J / (1 + sigma ** 2 * kappa)).sum() / J.sum())


def kappa_eff(J, kappa):
    """First-order noise amplification: d/d(sigma^2) of the retention."""
    return float((J * kappa).sum() / J.sum())


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = a.argsort()
    ranks = np.empty(len(a))
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def observed(df, method, sigma):
    col = "acc_1nn_mean" if "acc_1nn_mean" in df.columns else "mean"
    if sigma == 0:
        r = df[(df.method == method) & ((df.noise == "clean") | (df.level == 0.0))]
    else:
        r = df[(df.method == method) & (df.noise == "gaussian") & np.isclose(df.level, sigma)]
    if r.empty:
        raise SystemExit(f"missing observation {method} sigma={sigma}")
    return float(r[col].iloc[0])


def run(name, ytr, reps, sigmas):
    """reps: list of (label, X_space, W, observed_table, observed_method)."""
    stats, rows = [], []
    for label, Xs, W, table, obs_name in reps:
        J, kappa = direction_stats(W, Xs, ytr)
        a0 = observed(table, obs_name, 0.0)
        stats.append({"dataset": name, "method": label, "m": int(W.shape[0]),
                      "J_sum": float(J.sum()), "kappa_eff": kappa_eff(J, kappa)})
        for sigma in sigmas:
            obs = observed(table, obs_name, sigma)
            rho = retention(J, kappa, sigma)
            rows.append({"dataset": name, "method": label, "sigma": sigma,
                         "pred_ret": rho, "obs_ret": obs / a0,
                         "pred_acc": a0 * rho, "obs_acc": obs})
    return pd.DataFrame(stats), pd.DataFrame(rows)


def main():
    tuned = pd.read_csv(ec.RESULTS / "tuned_lda_summary.csv")
    uci_base = pd.read_csv(ec.ROOT / "results" / "noise_accuracy_summary.csv")
    mnist = pd.read_csv(ec.RESULTS / "mnist_accuracy_summary.csv")
    orl = pd.read_csv(ec.RESULTS / "orl_accuracy_summary.csv")

    # ------------------------------------------------------------------ UCI
    Xtr, y_uci, _, _ = ec.load_uci()
    pca = ec.PCA(30).fit(Xtr)
    lda = ec.LDA(reg=1.0).fit(Xtr, y_uci)
    uci_reps = [("Raw (64D)", Xtr, np.eye(64), uci_base, "Raw (64D)"),
                ("PCA-30", Xtr, pca.components_, uci_base, "PCA-30"),
                ("LDA-9 (tuned)", Xtr, lda.components_, tuned[tuned.dataset == "UCI-8x8"],
                 "LDA-9 (CV-tuned)")]

    # ---------------------------------------------------------------- MNIST
    Xtr, y_mnist, _, _ = ec.load_mnist()
    pca = ec.PCA(100).fit(Xtr)
    lda = ec.LDA(reg=3.0).fit(Xtr, y_mnist)
    mnist_reps = [("Raw (784D)", Xtr, np.eye(784), mnist, "Raw (784D)"),
                  ("PCA-100", Xtr, pca.components_, mnist, "PCA-100"),
                  ("LDA-9 (tuned)", Xtr, lda.components_, tuned[tuned.dataset == "MNIST-28x28"],
                   "LDA-9 (CV-tuned)")]

    # ------------------------------------------------------------------ ORL
    X, y = ec.load_orl()
    tr = np.concatenate([np.where(y == s)[0][:5] for s in range(40)])
    te = np.concatenate([np.where(y == s)[0][5:] for s in range(40)])
    Xtr, ytr = X[tr], y[tr]
    pca = ec.PCA(100).fit(Xtr)
    Ztr = pca.transform(Xtr)
    lda = ec.LDA(reg=1.0).fit(Ztr, ytr)
    orl_reps = [("Raw (10304D)", Xtr, np.eye(10304), orl, "Raw (10304D)"),
                ("PCA-100", Xtr, pca.components_, orl, "PCA-100"),
                ("PCA-100+LDA-39 (tuned)", Ztr, lda.components_,
                 tuned[tuned.dataset == "ORL-faces"], "PCA-100+LDA-39 (CV-tuned)")]

    st_uci, pr_uci = run("UCI-8x8", ytr=y_uci, reps=uci_reps, sigmas=[0.1, 0.2, 0.3])
    st_mn, pr_mn = run("MNIST-28x28", ytr=y_mnist, reps=mnist_reps, sigmas=[0.1, 0.2, 0.3, 0.5])
    st_or, pr_or = run("ORL-faces", ytr=ytr, reps=orl_reps, sigmas=[0.05, 0.1, 0.15, 0.2])

    stats = pd.concat([st_uci, st_mn, st_or], ignore_index=True)
    pred = pd.concat([pr_uci, pr_mn, pr_or], ignore_index=True)
    stats.to_csv(ec.RESULTS / "decision_rule_stats.csv", index=False)
    pred.to_csv(ec.RESULTS / "decision_rule_predictions.csv", index=False)

    pd.set_option("display.width", 200)
    print("=== per-representation statistics (training data only) ===")
    print(stats.round(4).to_string(index=False))

    print("\n=== retention: predicted vs observed ===")
    show = pred.copy()
    show["pred_ret"] = show.pred_ret.round(3)
    show["obs_ret"] = show.obs_ret.round(3)
    show["pred_acc"] = (show.pred_acc * 100).round(2)
    show["obs_acc"] = (show.obs_acc * 100).round(2)
    print(show.to_string(index=False))

    print("\n=== rank agreement (Spearman) between predicted and observed accuracy ===")
    for ds in pred.dataset.unique():
        d = pred[pred.dataset == ds]
        for sigma in sorted(d.sigma.unique()):
            s = d[d.sigma == sigma]
            print(f"{ds:12s} sigma={sigma:.2f}  n={len(s)}  spearman={spearman(s.pred_acc, s.obs_acc):.3f}")
        print(f"{ds:12s} pooled       n={len(d)}  spearman={spearman(d.pred_acc, d.obs_acc):.3f}")

    print("\n=== decision rule: predicted winner vs observed winner ===")
    hits = tot = 0
    for ds in pred.dataset.unique():
        d = pred[pred.dataset == ds]
        for sigma in sorted(d.sigma.unique()):
            s = d[d.sigma == sigma]
            pw = s.loc[s.pred_acc.idxmax(), "method"]
            ow = s.loc[s.obs_acc.idxmax(), "method"]
            ok = pw == ow
            hits += ok
            tot += 1
            print(f"{ds:12s} sigma={sigma:.2f}  predicted={pw:22s} observed={ow:22s} {'OK' if ok else 'MISS'}")
    print(f"winner accuracy: {hits}/{tot}")

    print("\n=== LDA-vs-PCA crossover (rule) ===")
    for ds in pred.dataset.unique():
        s = stats[stats.dataset == ds]
        l = s[s.method.str.contains("LDA")].iloc[0]
        p = s[s.method.str.contains("PCA")].iloc[0]
        d = pred[pred.dataset == ds]
        a_l = float((d[d.method == l.method].pred_acc / d[d.method == l.method].pred_ret).iloc[0])
        a_p = float((d[d.method == p.method].pred_acc / d[d.method == p.method].pred_ret).iloc[0])
        num = a_l - a_p
        den = a_p * l.kappa_eff - a_l * p.kappa_eff
        ratio = num / den if den else -1.0
        if ratio <= 0:
            print(f"{ds:12s} LDA {a_l*100:.2f}% (kappa_eff {l.kappa_eff:.2f}) vs PCA {a_p*100:.2f}% "
                  f"(kappa_eff {p.kappa_eff:.2f}) -> no crossover predicted")
        else:
            print(f"{ds:12s} LDA {a_l*100:.2f}% (kappa_eff {l.kappa_eff:.2f}) vs PCA {a_p*100:.2f}% "
                  f"(kappa_eff {p.kappa_eff:.2f}) -> crossover at sigma*={np.sqrt(ratio):.3f}")


if __name__ == "__main__":
    main()
