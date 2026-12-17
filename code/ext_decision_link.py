"""Link function for the decision rule: a probit model derived from a Gaussian
class-conditional model, compared with the linear version a(0) * rho.

Noise-propagation retention (see ext_decision_rule):

    rho(sigma) = S(sigma) / S(0),   S(sigma) = sum_i J_i / (1 + sigma^2 kappa_i).

Linear link:
    a_lin(sigma) = a(0) * rho(sigma).

Probit link: for a class against the rest the 1-NN error is Phi(-z), with z the
standardised class separation.  Assuming z is proportional to the square root
of the separability S, z(sigma) = z0 * sqrt(rho(sigma)) with
z0 = -Phi^{-1}(err(0)) and err(0) = 1 - a(0), hence

    err_pb(sigma) = Phi(-z0 * sqrt(rho(sigma))),
    a_pb(sigma)  = 1 - Phi(-z0 * sqrt(rho(sigma))).

Both links are calibrated on the clean accuracy a(0) only; rho comes from the
training set.  The predictions are validated against the observed 1-NN
accuracies of the main experiments (same representations, splits and noise
realisations, read from the saved result files -- no noise experiment is
re-run here).
"""
import math

import numpy as np
import pandas as pd

import ext_common as ec
from ext_decision_rule import direction_stats, retention, spearman, observed


# ---------------------------------------------------------------------------
# Normal distribution helpers (Phi and Phi^{-1})
# ---------------------------------------------------------------------------
def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p):
    from scipy.special import ndtri
    return float(ndtri(p))


def z0_of(a0):
    """Clean separation implied by the clean accuracy: z0 = -Phi^{-1}(1 - a0)."""
    err0 = max(1.0 - a0, 1e-12)
    return -norm_ppf(err0)


def pred_probit(a0, rho):
    z0 = z0_of(a0)
    return 1.0 - norm_cdf(-z0 * math.sqrt(max(rho, 0.0)))


# ---------------------------------------------------------------------------
# ORL high-noise observations (per-repeat accuracies, averaged here)
# ---------------------------------------------------------------------------
HIGH_SIGMAS = (0.3, 0.4, 0.5)
HIGH_MAP = {"Raw": "Raw (10304D)",
            "PCA-100": "PCA-100",
            "PCA-100+LDA-39": "PCA-100+LDA-39 (tuned)"}


def observed_high(high, label, sigma):
    src = [k for k, v in HIGH_MAP.items() if v == label]
    if not src:
        raise SystemExit(f"no high-noise mapping for {label}")
    r = high[np.isclose(high.sigma, sigma) & (high.method == src[0])]
    if r.empty:
        raise SystemExit(f"missing high-noise observation {label} sigma={sigma}")
    return float(r.acc.mean())


# ---------------------------------------------------------------------------
# Representations: rebuilt exactly as in ext_decision_rule.main()
# ---------------------------------------------------------------------------
def build():
    tuned = pd.read_csv(ec.RESULTS / "tuned_lda_summary.csv")
    uci_base = pd.read_csv(ec.ROOT / "results" / "noise_accuracy_summary.csv")
    mnist = pd.read_csv(ec.RESULTS / "mnist_accuracy_summary.csv")
    orl = pd.read_csv(ec.RESULTS / "orl_accuracy_summary.csv")
    high = pd.read_csv(ec.RESULTS / "orl_high_noise.csv")

    # ------------------------------------------------------------------ UCI
    Xtr, y_uci, _, _ = ec.load_uci()
    pca = ec.PCA(30).fit(Xtr)
    lda = ec.LDA(reg=1.0).fit(Xtr, y_uci)
    uci = dict(name="UCI-8x8", y=y_uci, sigmas=[0.1, 0.2, 0.3], high=None,
               pair=("LDA-9 (tuned)", "PCA-30"),
               reps=[("Raw (64D)", Xtr, np.eye(64), uci_base, "Raw (64D)"),
                     ("PCA-30", Xtr, pca.components_, uci_base, "PCA-30"),
                     ("LDA-9 (tuned)", Xtr, lda.components_,
                      tuned[tuned.dataset == "UCI-8x8"], "LDA-9 (CV-tuned)")])

    # ---------------------------------------------------------------- MNIST
    Xtr, y_mnist, _, _ = ec.load_mnist()
    pca = ec.PCA(100).fit(Xtr)
    lda = ec.LDA(reg=3.0).fit(Xtr, y_mnist)
    mn = dict(name="MNIST-28x28", y=y_mnist, sigmas=[0.1, 0.2, 0.3, 0.5], high=None,
              pair=("LDA-9 (tuned)", "PCA-100"),
              reps=[("Raw (784D)", Xtr, np.eye(784), mnist, "Raw (784D)"),
                    ("PCA-100", Xtr, pca.components_, mnist, "PCA-100"),
                    ("LDA-9 (tuned)", Xtr, lda.components_,
                     tuned[tuned.dataset == "MNIST-28x28"], "LDA-9 (CV-tuned)")])

    # ------------------------------------------------------------------ ORL
    X, y = ec.load_orl()
    tr = np.concatenate([np.where(y == s)[0][:5] for s in range(40)])
    te = np.concatenate([np.where(y == s)[0][5:] for s in range(40)])
    Xtr, ytr = X[tr], y[tr]
    pca = ec.PCA(100).fit(Xtr)
    Ztr = pca.transform(Xtr)
    lda = ec.LDA(reg=1.0).fit(Ztr, ytr)
    or_ = dict(name="ORL-faces", y=ytr, sigmas=[0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5],
               high=high, pair=("PCA-100+LDA-39 (tuned)", "PCA-100"),
               reps=[("Raw (10304D)", Xtr, np.eye(10304), orl, "Raw (10304D)"),
                     ("PCA-100", Xtr, pca.components_, orl, "PCA-100"),
                     ("PCA-100+LDA-39 (tuned)", Ztr, lda.components_,
                      tuned[tuned.dataset == "ORL-faces"], "PCA-100+LDA-39 (CV-tuned)")])
    return [uci, mn, or_]


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run(cfg):
    stats, rows = [], []
    name, ytr = cfg["name"], cfg["y"]
    for label, Xs, W, table, obs_name in cfg["reps"]:
        J, kappa = direction_stats(W, Xs, ytr)
        a0 = observed(table, obs_name, 0.0)
        z0 = z0_of(a0)
        stats.append({"dataset": name, "method": label, "J_sum": float(J.sum()),
                      "kappa_eff": float((J * kappa).sum() / J.sum()), "a0": a0, "z0": z0})
        for sigma in cfg["sigmas"]:
            if cfg["high"] is not None and sigma in HIGH_SIGMAS:
                obs = observed_high(cfg["high"], label, sigma)
            else:
                obs = observed(table, obs_name, sigma)
            rho = retention(J, kappa, sigma)
            rows.append({"dataset": name, "sigma": sigma, "method": label,
                         "obs_acc": obs, "pred_linear": a0 * rho,
                         "pred_probit": pred_probit(a0, rho), "rho": rho})
    return pd.DataFrame(stats), pd.DataFrame(rows)


def main():
    log = open(ec.RESULTS / "decision_link.log", "w")

    def out(*args):
        line = " ".join(str(a) for a in args)
        print(line)
        log.write(line + "\n")

    configs = build()
    st, pr = [], []
    for c in configs:
        s, p = run(c)
        st.append(s)
        pr.append(p)
    stats = pd.concat(st, ignore_index=True)
    pred = pd.concat(pr, ignore_index=True)
    pred[["dataset", "sigma", "method", "obs_acc", "pred_linear",
          "pred_probit"]].to_csv(ec.RESULTS / "decision_link.csv", index=False)

    out("=== link functions for the decision rule ===")
    out("retention from noise propagation: rho(sigma) = S(sigma)/S(0), "
        "S(sigma) = sum_i J_i/(1+sigma^2 kappa_i)")
    out("linear link:  a_lin(sigma) = a(0) * rho(sigma)")
    out("probit link:  a_pb(sigma)  = 1 - Phi(-z0*sqrt(rho(sigma))),  "
        "z0 = -Phi^{-1}(1-a(0))")
    out("")
    out("=== calibration constants (clean data only) ===")
    out(stats.round(4).to_string(index=False))

    out("")
    out("=== observations and predictions ===")
    show = pred.copy()
    show["obs_acc"] = (show.obs_acc * 100).round(2)
    show["pred_linear"] = (show.pred_linear * 100).round(2)
    show["pred_probit"] = (show.pred_probit * 100).round(2)
    out(show[["dataset", "sigma", "method", "obs_acc", "pred_linear",
              "pred_probit"]].to_string(index=False))

    out("")
    out("=== Spearman(predicted, observed) over all points of each dataset ===")
    for ds in pred.dataset.unique():
        d = pred[pred.dataset == ds]
        out(f"{ds:12s} n={len(d):2d}  linear={spearman(d.pred_linear, d.obs_acc):+.3f}  "
            f"probit={spearman(d.pred_probit, d.obs_acc):+.3f}")

    out("")
    out("=== pairwise LDA-vs-PCA winner at every noise level (matches/total) ===")
    for cfg in configs:
        ds = cfg["name"]
        l_name, p_name = cfg["pair"]
        d = pred[pred.dataset == ds]
        hits = {"linear": 0, "probit": 0}
        tot = 0
        for sigma in sorted(d.sigma.unique()):
            s = d[d.sigma == sigma]
            o = s.set_index("method").obs_acc
            obs_lda_wins = o[l_name] >= o[p_name]
            line = f"{ds:12s} sigma={sigma:.2f}  observed={'LDA' if obs_lda_wins else 'PCA'}  "
            for link in ("linear", "probit"):
                p = s.set_index("method")[f"pred_{link}"]
                ok = (p[l_name] >= p[p_name]) == obs_lda_wins
                hits[link] += ok
                line += f"{link}={'LDA' if p[l_name] >= p[p_name] else 'PCA'}{' OK ' if ok else ' MISS'}"
            tot += 1
            out(line)
        out(f"{ds:12s} totals: linear {hits['linear']}/{tot}   probit {hits['probit']}/{tot}")

    out("")
    out("=== consistency checks against the saved decision-rule outputs ===")
    old_pred = pd.read_csv(ec.RESULTS / "decision_rule_predictions.csv")
    old_stats = pd.read_csv(ec.RESULTS / "decision_rule_stats.csv")
    dl = dp = 0.0
    for _, r in old_pred.iterrows():
        m = pred[(pred.dataset == r.dataset) & (pred.method == r.method)
                 & np.isclose(pred.sigma, r.sigma)]
        dl = max(dl, abs(float(m.pred_linear.iloc[0]) - r.pred_acc))
        dp = max(dp, abs(float(m.obs_acc.iloc[0]) - r.obs_acc))
    dJ = dk = 0.0
    for _, r in old_stats.iterrows():
        m = stats[(stats.dataset == r.dataset) & (stats.method == r.method)]
        dJ = max(dJ, abs(float(m.J_sum.iloc[0]) - r.J_sum))
        dk = max(dk, abs(float(m.kappa_eff.iloc[0]) - r.kappa_eff))
    out(f"max |pred_linear - saved pred_acc| = {dl:.2e}")
    out(f"max |obs_acc     - saved obs_acc|  = {dp:.2e}")
    out(f"max |J_sum       - saved J_sum|    = {dJ:.2e}")
    out(f"max |kappa_eff   - saved kappa|    = {dk:.2e}")

    out("")
    out("=== notes ===")
    out("- The probit link is binary in nature (one class vs the rest): as rho -> 0")
    out("  it saturates at Phi(0) = 0.5, so it cannot represent accuracies below 50%,")
    out("  whereas the 10-class observations do go lower (chance = 10%).")
    out("- ORL levels 0.3/0.4/0.5 come from orl_high_noise.csv (mean over 10 repeats,")
    out("  methods Raw/PCA-100/PCA-100+LDA-39 mapped to the three representations);")
    out("  the other levels reuse the summaries of the main experiments.")
    out("- sigma = 0 is not tabulated: both links are anchored there by construction.")
    log.close()


if __name__ == "__main__":
    main()
