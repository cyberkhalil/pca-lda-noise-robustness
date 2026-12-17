"""Stronger statistics for the extended results.

Adds, on top of ``ext_stats.py`` (which used the exact Wilcoxon test + Holm):

* paired bootstrap 95% CI of the mean accuracy difference (10,000 resamples,
  fixed seeds),
* Cliff's delta effect size,
* the Nadeau-Bengio corrected resampled t-test for the ORL cross-validation
  runs (5 folds x 5 repeats), with Holm correction across conditions.

Only saved repeated runs are read; no experiment is re-executed.
NumPy, pandas and SciPy are used (scikit-learn is not installed and not needed).

Outputs
-------
results_ext/stats_strong.csv
results_ext/stats_strong.md
"""
import numpy as np
import pandas as pd
from scipy import stats

import ext_common as ec

N_BOOT = 10_000
BASE_SEED = 20261217
OUT_CSV = ec.RESULTS / "stats_strong.csv"
OUT_MD = ec.RESULTS / "stats_strong.md"

UCI_PCA, UCI_LDA = "PCA-30", "LDA-9 (CV-tuned)"
ORL_A, ORL_B = "PCA-100", "PCA-100+LDA-39"
# ORL CV protocol: 10 images per person, 2 held out per fold, 8 for training.
ORL_N_TEST, ORL_N_TRAIN = 2, 8


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def cliffs_delta(x, y):
    """Cliff's delta with the standard all-pairs estimator.

    d = (#{x_i > y_j} - #{x_i < y_j}) / (n * m); positive means the first
    sample tends to be larger. Magnitudes: 0.147 small, 0.33 medium,
    0.474 large (Romano et al., 2006).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def bootstrap_mean_ci(d, seed, n_boot=N_BOOT):
    """95% percentile bootstrap CI of mean(d).

    Resampling the paired differences is equivalent to paired resampling of
    the two methods over repeats; for ORL the units are fold means (cluster
    bootstrap over folds).
    """
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def nadeau_bengio(d_fold, r, n_test=ORL_N_TEST, n_train=ORL_N_TRAIN):
    """Nadeau-Bengio corrected resampled t-test over k folds.

    d_fold : per-fold mean differences (repeats averaged inside each fold)
    r      : repeats per fold
    t = mean(d) / sqrt((1/(k*r) + n_test/n_train) * var(d)), df = k - 1.
    """
    d = np.asarray(d_fold, dtype=float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0.0:
        if np.isclose(d.mean(), 0.0):
            return 0.0, 1.0
        return float(np.inf if d.mean() > 0 else -np.inf), 0.0
    t = float(d.mean() / np.sqrt((1.0 / (k * r) + n_test / n_train) * var))
    return t, float(2.0 * stats.t.sf(abs(t), df=k - 1))


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------
def uci_rows():
    """PCA-30 vs CV-tuned LDA-9 on UCI, per noise level (10 paired repeats)."""
    base = pd.read_csv(ec.ROOT / "results" / "noise_accuracy.csv")
    tuned = pd.read_csv(ec.RESULTS / "tuned_lda.csv")

    a = base[base.method == UCI_PCA][["noise", "level", "repeat", "acc_1nn"]]
    a = a.rename(columns={"acc_1nn": "acc_a"})
    b = tuned[(tuned.dataset == "UCI-8x8") & (tuned.method == UCI_LDA)]
    b = b[["noise", "level", "repeat", "acc_1nn"]].rename(columns={"acc_1nn": "acc_b"})
    m = a.merge(b, on=["noise", "level", "repeat"], how="inner", validate="one_to_one")

    eps = 1e-9
    keep = (((m.noise == "gaussian") & m.level.between(0.05 - eps, 0.4 + eps))
            | ((m.noise == "saltpepper") & m.level.between(0.05 - eps, 0.2 + eps)))
    m = m[keep]

    order = {"gaussian": 0, "saltpepper": 1}
    rows = []
    groups = sorted(m.groupby(["noise", "level"]), key=lambda kv: (order[kv[0][0]], kv[0][1]))
    for i, ((noise, level), g) in enumerate(groups):
        g = g.sort_values("repeat")
        x, y = g.acc_a.values, g.acc_b.values
        lo, hi = bootstrap_mean_ci(x - y, seed=BASE_SEED + i)
        rows.append({
            "dataset": "UCI-8x8",
            "comparison": f"{UCI_PCA} vs {UCI_LDA}",
            "noise": noise,
            "level": float(level),
            "mean_diff_pp": (x - y).mean() * 100,
            "ci_lo_pp": lo * 100,
            "ci_hi_pp": hi * 100,
            "cliffs_delta": cliffs_delta(x, y),
            "test": "Wilcoxon signed-rank (exact)",
            "p_value": ec.wilcoxon_signed_rank(x, y),
        })
    return rows


def orl_rows():
    """PCA-100 vs PCA-100+LDA-39 on ORL CV, Nadeau-Bengio t-test per condition."""
    cv = pd.read_csv(ec.RESULTS / "orl_cv.csv")
    piv = cv.pivot_table(index=["noise", "level", "fold", "repeat"],
                         columns="method", values="acc")

    order = {"clean": 0, "gaussian": 1, "saltpepper": 2}
    rows = []
    groups = sorted(piv.groupby(level=["noise", "level"]),
                    key=lambda kv: (order[kv[0][0]], kv[0][1]))
    for i, ((noise, level), g) in enumerate(groups):
        fm_a = g[ORL_A].groupby(level="fold").mean()
        fm_b = g[ORL_B].groupby(level="fold").mean()
        d = (fm_a - fm_b).values
        r = int(g.index.get_level_values("repeat").nunique())
        t, p = nadeau_bengio(d, r)
        lo, hi = bootstrap_mean_ci(d, seed=BASE_SEED + 100 + i)
        rows.append({
            "dataset": "ORL-faces",
            "comparison": f"{ORL_A} vs {ORL_B}",
            "noise": noise,
            "level": float(level),
            "mean_diff_pp": d.mean() * 100,
            "ci_lo_pp": lo * 100,
            "ci_hi_pp": hi * 100,
            "cliffs_delta": cliffs_delta(fm_a.values, fm_b.values),
            "test": f"Nadeau-Bengio corrected t (df={len(d) - 1}, r={r})",
            "p_value": p,
            "t_stat": t,
        })
    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_markdown(df):
    uci = df[df.dataset == "UCI-8x8"]
    orl = df[df.dataset == "ORL-faces"]
    big = uci.loc[uci.mean_diff_pp.idxmax()]
    small = uci.loc[uci.mean_diff_pp.idxmin()]
    best_orl = orl.loc[orl.p_value.idxmin()]
    lines = [
        "# Stronger statistics (bootstrap CI, Cliff's delta, corrected t-test)",
        "",
        "All figures are on the saved repeated runs; nothing was re-executed. "
        "Differences are `first method - second method` in percentage points (pp), "
        "so a positive UCI difference favours PCA-30 and a negative ORL difference "
        "favours adding LDA.",
        "",
        "## Top 5 numbers",
        "",
        f"1. **UCI, PCA-30 vs CV-tuned LDA-9:** PCA-30 wins at "
        f"**{int((uci.mean_diff_pp > 0).sum())}/{len(uci)}** noise levels, "
        f"gaps from **{small.mean_diff_pp:+.2f} pp** ({small.noise} {small.level:g}) to "
        f"**{big.mean_diff_pp:+.2f} pp** ({big.noise} {big.level:g}).",
        f"2. **Largest UCI gap** ({big.noise} {big.level:g}): "
        f"**{big.mean_diff_pp:+.2f} pp**, 95% CI "
        f"[{big.ci_lo_pp:+.2f}, {big.ci_hi_pp:+.2f}], Cliff's delta = {big.cliffs_delta:.2f}, "
        f"p_Holm = {big.p_holm:.4f}.",
        f"3. **Smallest UCI gap** ({small.noise} {small.level:g}): "
        f"**{small.mean_diff_pp:+.2f} pp**, 95% CI "
        f"[{small.ci_lo_pp:+.2f}, {small.ci_hi_pp:+.2f}], Cliff's delta = {small.cliffs_delta:.2f}, "
        f"p_Holm = {small.p_holm:.4f}.",
        f"4. **Holm across the whole UCI family (10 tests):** every exact Wilcoxon "
        f"p-value equals the minimum attainable with n=10 (2/2^10 = 0.00195), so all "
        f"adjusted values are **p_Holm = {uci.p_holm.max():.4f}** - the PCA-30 lead "
        f"survives family-wise correction at alpha = 0.05.",
        f"5. **ORL CV, PCA-100 vs PCA-100+LDA-39 (Nadeau-Bengio):** the strongest "
        f"condition is {best_orl.noise} {best_orl.level:g} with "
        f"**{best_orl.mean_diff_pp:+.2f} pp** (LDA gains "
        f"{-best_orl.mean_diff_pp:.2f} pp), t = {best_orl.t_stat:+.2f}, "
        f"p = {best_orl.p_value:.3f}, p_Holm = {best_orl.p_holm:.3f} - **no condition is "
        f"significant**, the ORL advantage of LDA is not established.",
        "",
        "## Notes and limits",
        "",
        "- **UCI:** PCA-30 repeats come from `results/noise_accuracy.csv`, the "
        "CV-tuned LDA-9 repeats from `results_ext/tuned_lda.csv`; pairs are joined "
        "on (noise, level, repeat), 10 repeats each. Bootstrap: 10,000 paired "
        "resamples, fixed seeds. Cliff's delta uses all 10x10 cross pairs.",
        "- **Gaussian 0.4 not available:** the saved runs stop at gaussian 0.3, so "
        "the requested 0.05-0.4 range could only be covered up to 0.3; saltpepper "
        "0.05-0.2 is complete.",
        "- **MNIST not tested:** `tuned_lda.csv` contains no PCA-100 repeats "
        "(only LDA-9 and PCA-100+LDA-9), and the summary file gives no per-repeat "
        "values, so the paired test against PCA-100 cannot be computed from the "
        "provided inputs.",
        "- **ORL:** `orl_cv.csv` has 5 folds x 5 repeats for gaussian 0.1, "
        "gaussian 0.2 and saltpepper 0.2, but only 1 repeat per fold for clean "
        "(r = 1 in its formula) and no saltpepper 0.1. d is the per-fold mean "
        "difference; df = 4; the CI is a cluster bootstrap over the 5 folds.",
        "- Holm is applied within each dataset family (10 UCI tests; 4 ORL tests).",
        "",
        "## Table",
        "",
        "| dataset | comparison | noise | level | diff (pp) | 95% CI | Cliff's d | p | p_Holm |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r.dataset} | {r.comparison} | {r.noise} | {r.level:g} | "
            f"{r.mean_diff_pp:+.2f} | [{r.ci_lo_pp:+.2f}, {r.ci_hi_pp:+.2f}] | "
            f"{r.cliffs_delta:+.2f} | {r.p_value:.4f} | {r.p_holm:.4f} |")
    OUT_MD.write_text("\n".join(lines) + "\n")


def main():
    rows = uci_rows() + orl_rows()
    df = pd.DataFrame(rows)

    df["p_holm"] = np.nan
    for _, g in df.groupby("dataset"):
        df.loc[g.index, "p_holm"] = ec.holm(g.p_value.values)

    cols = ["dataset", "comparison", "noise", "level", "mean_diff_pp",
            "ci_lo_pp", "ci_hi_pp", "cliffs_delta", "test", "p_value", "p_holm"]
    out = df[cols].copy()
    for c in ["mean_diff_pp", "ci_lo_pp", "ci_hi_pp", "cliffs_delta"]:
        out[c] = out[c].round(4)
    out["p_value"] = out["p_value"].round(6)
    out["p_holm"] = out["p_holm"].round(6)
    out.to_csv(OUT_CSV, index=False)

    write_markdown(df)
    print(out.to_string(index=False))
    print(f"\nwritten {OUT_CSV}")
    print(f"written {OUT_MD}")


if __name__ == "__main__":
    main()
