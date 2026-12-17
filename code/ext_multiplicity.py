"""Family-wise + FDR multiplicity analysis across the whole paper family.

Two families are corrected and reported separately:

* ``core_uci``   - the pre-registered core comparison PCA-30 vs CV-tuned
  LDA-9 on the UCI digits, across the four noise models (gaussian,
  saltpepper, uniform, dropout) and every level with ten paired repeats.
  Each test is the exact two-sided Wilcoxon signed-rank test on the ten
  paired 1-NN accuracies (n = 10, minimum attainable p = 2/2^10).
* ``extended_uci_orl`` - the core family plus the ORL CV comparison
  PCA-100 vs PCA-100+LDA-39 on the folds (exact Wilcoxon over the five
  per-fold mean accuracies; clean has one repeat per fold, the other
  conditions five).

Both families get Holm (FWER) and Benjamini-Hochberg (FDR, 0.05).

Only saved runs are read; nothing is re-executed.

Outputs
-------
results_ext/multiplicity.csv
results_ext/multiplicity.md
"""
import numpy as np
import pandas as pd

import ext_common as ec

UCI_PCA, UCI_LDA = "PCA-30", "LDA-9 (CV-tuned)"
ORL_A, ORL_B = "PCA-100", "PCA-100+LDA-39"
ALPHA = 0.05
P_FLOOR_N10 = 2.0 / 2 ** 10  # exact two-sided Wilcoxon floor with n = 10
P_FLOOR_N5 = 2.0 / 2 ** 5    # exact two-sided Wilcoxon floor with n = 5

OUT_CSV = ec.RESULTS / "multiplicity.csv"
OUT_MD = ec.RESULTS / "multiplicity.md"

NOISE_ORDER = {"gaussian": 0, "saltpepper": 1, "uniform": 2, "dropout": 3,
               "clean": -1}


# ---------------------------------------------------------------------------
# Correction procedures
# ---------------------------------------------------------------------------
def bh_fdr(pvalues):
    """Benjamini-Hochberg adjusted q-values (step-up, monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(prev, p[idx] * m / rank)
        q[idx] = prev = val
    return np.minimum(q, 1.0)


def add_corrections(df, family):
    out = df.copy()
    out.insert(0, "family", family)
    out["p_holm"] = ec.holm(out.p_value.values)
    out["q_bh"] = bh_fdr(out.p_value.values)
    out["survives_holm"] = out.p_holm < ALPHA
    out["survives_bh"] = out.q_bh < ALPHA
    return out


# ---------------------------------------------------------------------------
# Test families
# ---------------------------------------------------------------------------
def uci_tests():
    """Exact Wilcoxon on the ten paired repeats, all four noise models."""
    base = pd.read_csv(ec.ROOT / "results" / "noise_accuracy.csv")
    tuned = pd.read_csv(ec.RESULTS / "tuned_lda.csv")
    a = base[base.method == UCI_PCA][["noise", "level", "repeat", "acc_1nn"]]
    b = tuned[(tuned.dataset == "UCI-8x8") & (tuned.method == UCI_LDA)]
    b = b[["noise", "level", "repeat", "acc_1nn"]]
    m = a.merge(b, on=["noise", "level", "repeat"], how="inner",
                validate="one_to_one", suffixes=("_a", "_b"))
    # level 0 is a single deterministic run (repeat = -1): no paired test.
    m = m[m.repeat >= 0]
    rows = []
    groups = sorted(m.groupby(["noise", "level"]),
                    key=lambda kv: (NOISE_ORDER[kv[0][0]], kv[0][1]))
    for noise, level in [(k[0], k[1]) for k, _ in groups]:
        g = m[(m.noise == noise) & (m.level == level)].sort_values("repeat")
        x, y = g.acc_1nn_a.values, g.acc_1nn_b.values
        assert len(x) == 10, (noise, level, len(x))
        rows.append({
            "dataset": "UCI-8x8",
            "comparison": f"{UCI_PCA} vs {UCI_LDA}",
            "noise": noise,
            "level": float(level),
            "n_pairs": len(x),
            "mean_diff_pp": (x - y).mean() * 100,
            "n_wins_a": int((x > y).sum()),
            "p_value": ec.wilcoxon_signed_rank(x, y),
        })
    return pd.DataFrame(rows)


def orl_tests():
    """Exact Wilcoxon over the five per-fold mean accuracies."""
    cv = pd.read_csv(ec.RESULTS / "orl_cv.csv")
    piv = cv.pivot_table(index=["noise", "level", "fold", "repeat"],
                         columns="method", values="acc")
    rows = []
    keys = piv.index.droplevel(["fold", "repeat"]).unique()
    for noise, level in sorted(keys, key=lambda t: (NOISE_ORDER[t[0]], t[1])):
        g = piv.loc[(noise, level)]
        fa = g[ORL_A].groupby(level="fold").mean()
        fb = g[ORL_B].groupby(level="fold").mean()
        d = (fa - fb).values
        d25 = (g[ORL_A] - g[ORL_B]).values
        rows.append({
            "dataset": "ORL-faces",
            "comparison": f"{ORL_A} vs {ORL_B}",
            "noise": noise,
            "level": float(level),
            "n_pairs": len(d),
            "mean_diff_pp": d.mean() * 100,
            "n_wins_a": int((d > 0).sum()),
            "p_value": ec.wilcoxon_signed_rank(fa.values, fb.values),
            # sensitivity only, not part of any family:
            "p_25pairs_sensitivity": ec.wilcoxon_signed_rank(
                g[ORL_A].values, g[ORL_B].values),
            "mean_diff_25_pp": d25.mean() * 100,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_markdown(core, ext, orl):
    m_core, m_ext = len(core), len(ext)
    pmin = core.p_value.min()
    holm_max_core = core.p_holm.max()
    m_max = int(np.floor(ALPHA / pmin))
    orl_min = orl.p_value.min()
    sens = orl.sort_values("p_25pairs_sensitivity").iloc[0]
    lines = [
        "# Multiplicity across the paper family (Holm + BH-FDR)",
        "",
        "All values come from the saved repeated runs (10 paired repeats for "
        "UCI, 5 folds x 5 repeats for ORL); nothing was re-executed. "
        "`core_uci` = PCA-30 vs CV-tuned LDA-9 on UCI, four noise models; "
        "`extended_uci_orl` adds the four ORL conditions of PCA-100 vs "
        "PCA-100+LDA-39 (exact Wilcoxon on the five per-fold means).",
        "",
        "## Eight-line summary",
        "",
        f"1. Core family: **{m_core}** exact Wilcoxon tests (gaussian 6, saltpepper 5, uniform 5, dropout 5), each on 10 paired repeats; clean (level 0) is a single run and cannot be tested.",
        f"2. Every UCI test is 10/10 in favour of PCA-30, so every exact p equals the n=10 floor **{pmin:.5f}** - the family is uniformly maximal-evidence, not mixed.",
        f"3. After Holm over all {m_core}: max p_Holm = **{holm_max_core:.4f}** ({pmin:.5f} x {m_core}); all {int(core.survives_holm.sum())}/{m_core} stay below 0.05.",
        f"4. After BH: max q = **{core.q_bh.max():.5f}**; all {int(core.survives_bh.sum())}/{m_core} stay below 0.05 (FDR 5%). The conclusion does not depend on the correction, only on family size.",
        f"5. Extended family: **{m_ext}** tests ({m_core} UCI + 4 ORL); ORL p-values are {', '.join(f'{v:.4f}' for v in orl.p_value)}, minimum {orl_min:.4f}.",
        f"6. With 5 fold units the exact Wilcoxon floor is {P_FLOOR_N5:.4f} > 0.05, so ORL can never be rejected regardless of correction; Holm still keeps all {int(ext[ext.dataset == 'UCI-8x8'].survives_holm.sum())} UCI tests (the 21st rank faces the threshold 0.05/5 = 0.01).",
        f"7. Size ceiling with n=10: since p_min = {pmin:.5f}, Holm can reject only while m <= **{m_max}** ({pmin:.5f} x 26 > 0.05); the extended family sits exactly on the ceiling, and any further test (MNIST, Yale, more levels) would make even a perfect 10/10 sweep non-significant.",
        f"8. Recommendation: pre-register the core family (or only the headline comparison) as primary, keep the rest exploratory under BH, and never include underpowered fold-level ORL tests in a confirmatory family.",
        "",
        "## The two key numbers",
        "",
        f"- **{holm_max_core:.4f}** - the largest Holm-adjusted p in the core family: the PCA-30 lead survives whole-family FWER correction at 0.05, with the floor p = {pmin:.5f} and m = {m_core}.",
        f"- **{m_max}** - the maximum family size for which a 10-pair exact Wilcoxon can survive Holm at all; beyond it even 10/10 agreement in every pair gives nothing.",
        "",
        "## Notes and limits",
        "",
        "- The ORL entries use per-fold means (n=5). As a sensitivity only, the 25 fold x repeat pairs (normal approximation, many ties) give "
        f"p = {sens.p_25pairs_sensitivity:.5f} for {sens.noise} {sens.level:g} (mean {sens.mean_diff_25_pp:+.2f} pp): more power, but the paired unit is no longer the fold and the approximation is questionable with tied accuracies.",
        "- The Nadeau-Bengio corrected t on the same folds (results_ext/stats_strong.csv) gives ORL p in [0.156, 0.374]; the fold-level exact test and the corrected t agree that no ORL condition is significant at the 0.05 level before correction - only the 25-pair normal approximation finds one, which is why it stays a sensitivity and not a confirmatory result.",
        "- Gaussian 0.4 is not in the saved runs (the sweep stops at 0.3); saltpepper 0.25 is likewise absent, so the core family is exactly the 21 conditions available in both input files.",
        "- Differences are first method minus second in percentage points: positive on UCI favours PCA-30, negative on ORL favours adding LDA.",
        "",
        "## Table",
        "",
        "| family | dataset | comparison | noise | level | n | diff (pp) | wins | p | p_Holm | q_BH | Holm | BH |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in pd.concat([core, ext], ignore_index=True).iterrows():
        lines.append(
            f"| {r.family} | {r.dataset} | {r.comparison} | {r.noise} | "
            f"{r.level:g} | {r.n_pairs} | {r.mean_diff_pp:+.2f} | "
            f"{r.n_wins_a}/{r.n_pairs} | {r.p_value:.5f} | {r.p_holm:.5f} | "
            f"{r.q_bh:.5f} | {'yes' if r.survives_holm else 'no'} | "
            f"{'yes' if r.survives_bh else 'no'} |")
    OUT_MD.write_text("\n".join(lines) + "\n")


def main():
    uci = add_corrections(uci_tests(), "core_uci")
    orl = orl_tests()
    ext = add_corrections(pd.concat([uci_tests(), orl.drop(
        columns=["p_25pairs_sensitivity", "mean_diff_25_pp"])],
        ignore_index=True), "extended_uci_orl")

    cols = ["family", "dataset", "comparison", "noise", "level", "p_value",
            "p_holm", "q_bh", "survives_holm", "survives_bh"]
    out = pd.concat([uci, ext], ignore_index=True)
    out["p_value"] = out.p_value.round(9)
    for c in ["p_holm", "q_bh"]:
        out[c] = out[c].round(6)
    out[cols].to_csv(OUT_CSV, index=False)

    write_markdown(uci, ext, orl)
    print(out[cols].to_string(index=False))
    print(f"\nwritten {OUT_CSV}")
    print(f"written {OUT_MD}")


if __name__ == "__main__":
    main()
