"""Paired statistical tests on the repeated noise experiments (UCI digits)."""
import numpy as np
import pandas as pd

import ext_common as ec

PAIRS = [
    ("PCA-30", "LDA-9"),
    ("PCA-30", "Raw (64D)"),
    ("PCA-30+LDA-9", "LDA-9"),
    ("PCA-95% (29)", "PCA-10"),
]
PRETTY = {"PCA-30": "PCA-30", "LDA-9": "LDA-9", "Raw (64D)": "Raw",
          "PCA-30+LDA-9": "PCA-30+LDA-9", "PCA-95% (29)": "PCA-95\\%", "PCA-10": "PCA-10"}


def main():
    df = pd.read_csv(ec.ROOT / "results" / "noise_accuracy.csv")
    rows = []
    for noise in df.noise.unique():
        sub = df[df.noise == noise]
        for level in sorted(sub.level.unique()):
            if level == 0:
                continue
            piv = sub[sub.level == level].pivot_table(index="repeat", columns="method", values="acc_1nn")
            for a, b in PAIRS:
                diff = piv[a].values - piv[b].values
                p = ec.wilcoxon_signed_rank(piv[a].values, piv[b].values)
                lo, hi = ec.bootstrap_ci(diff, seed=hash((noise, level, a, b)) % 2**32)
                rows.append({"noise": noise, "level": level, "method_a": a, "method_b": b,
                             "mean_a": piv[a].mean(), "mean_b": piv[b].mean(),
                             "mean_diff_pp": diff.mean() * 100,
                             "diff_ci_low_pp": lo * 100, "diff_ci_high_pp": hi * 100,
                             "p_raw": p})
    out = pd.DataFrame(rows)
    # Holm correction within each (noise, pair) family across levels
    out["p_holm"] = 0.0
    for (noise, a, b), g in out.groupby(["noise", "method_a", "method_b"]):
        out.loc[g.index, "p_holm"] = ec.holm(g.p_raw.values)
    out.to_csv(ec.RESULTS / "stats_tests.csv", index=False)
    print(out.round(4).to_string(index=False))

    # LaTeX table for the main pair PCA-30 vs LDA-9
    main = out[(out.method_a == "PCA-30") & (out.method_b == "LDA-9")]
    lines = [r"\begin{tabular}{llcc}", r"\toprule",
             r"Noise & Level & $\Delta$ acc. (pp) & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for _, r in main.iterrows():
        lines.append(f"{r.noise} & {r.level:g} & {r.mean_diff_pp:+.1f} & "
                     f"{'$<$0.001' if r.p_holm < 0.001 else f'{r.p_holm:.3f}'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ec.ROOT / "paper" / "tables" / "tab_stats.tex").write_text("\n".join(lines))
    print("written tab_stats.tex")


if __name__ == "__main__":
    main()
