"""LaTeX tables for the extended experiments."""
from pathlib import Path

import numpy as np
import pandas as pd

import ext_common as ec

TAB = ec.ROOT / "paper" / "tables"
TAB.mkdir(parents=True, exist_ok=True)


def tab_cv():
    s = pd.read_csv(ec.RESULTS / "cv_accuracy_summary.csv")
    methods = ["Raw (64D)", "PCA-30", "PCA-95% (29)", "LDA-9", "PCA-30+LDA-9"]
    pretty = {"Raw (64D)": "Raw (64D)", "PCA-30": "PCA-30", "PCA-95% (29)": "PCA-95\\% (29)",
              "LDA-9": "LDA-9", "PCA-30+LDA-9": "PCA-30+LDA-9"}
    levels = [("clean", 0.0, "Clean"), ("gaussian", 0.2, "Gaussian 0.2"), ("gaussian", 0.3, "Gaussian 0.3"),
              ("saltpepper", 0.2, "S\\&P 0.2")]
    lines = [r"\begin{tabular}{l" + "c" * len(levels) + "}", r"\toprule",
             "Method & " + " & ".join(l[2] for l in levels) + r" \\", r"\midrule"]
    for m in methods:
        cells = []
        for noise, level, _ in levels:
            row = s[(s.noise == noise) & (s.level == level) & (s.method == m)]
            if row.empty:
                cells.append("--")
            else:
                cells.append(f"{row['mean'].values[0]*100:.2f}$\\pm${row['std'].values[0]*100:.2f}")
        lines.append(f"{pretty[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_cv.tex").write_text("\n".join(lines))


def tab_orl():
    s = pd.read_csv(ec.RESULTS / "orl_accuracy_summary.csv")
    methods = ["Raw (10304D)", "PCA-20", "PCA-50", "PCA-100", "PCA-95% (110)", "PCA-100+LDA-39"]
    levels = [("clean", 0.0, "Clean"), ("gaussian", 0.1, "G 0.10"), ("gaussian", 0.2, "G 0.20"),
              ("saltpepper", 0.1, "S\\&P 0.10"), ("saltpepper", 0.2, "S\\&P 0.20")]
    lines = [r"\begin{tabular}{l" + "c" * len(levels) + "}", r"\toprule",
             "Method & " + " & ".join(l[2] for l in levels) + r" \\", r"\midrule"]
    for m in methods:
        cells = []
        for noise, level, _ in levels:
            row = s[(s.noise == noise) & (s.level == level) & (s.method == m)]
            cells.append("--" if row.empty else f"{row['mean'].values[0]*100:.1f}")
        lines.append(f"{m.replace('10304D', '10304D').replace('100+LDA-39', '100$+$LDA-39')} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_orl.tex").write_text("\n".join(lines))


def tab_mnist():
    p = ec.RESULTS / "mnist_accuracy_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    methods = ["Raw (784D)", "PCA-50", "PCA-100", "PCA-200", "PCA-95% (152)", "LDA-9", "PCA-100+LDA-9"]
    methods = [m for m in methods if m in set(s.method)]
    levels = [("clean", 0.0, "Clean"), ("gaussian", 0.3, "G 0.3"), ("gaussian", 0.5, "G 0.5"),
              ("saltpepper", 0.2, "S\\&P 0.2"), ("saltpepper", 0.3, "S\\&P 0.3")]
    lines = [r"\begin{tabular}{l" + "c" * len(levels) + "}", r"\toprule",
             "Method & " + " & ".join(l[2] for l in levels) + r" \\", r"\midrule"]
    for m in methods:
        cells = []
        for noise, level, _ in levels:
            row = s[(s.noise == noise) & (s.level == level) & (s.method == m)]
            cells.append("--" if row.empty else f"{row['mean'].values[0]*100:.2f}")
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_mnist.tex").write_text("\n".join(lines))


def tab_shrinkage():
    s = pd.read_csv(ec.RESULTS / "lda_shrinkage_summary.csv")
    rows = []
    for ds in s.dataset.unique():
        for noise, level in [("clean", 0.0), ("gaussian", 0.2), ("gaussian", 0.3), ("saltpepper", 0.2)]:
            g = s[(s.dataset == ds) & (s.noise == noise) & (s.level == level)]
            if g.empty:
                continue
            best = g.loc[g["mean"].idxmax()]
            default = g[np.isclose(g.reg, 1e-3)]
            rows.append({"dataset": ds, "noise": noise, "level": level,
                         "best_reg": best.reg, "best": best["mean"],
                         "default": default["mean"].values[0] if len(default) else np.nan})
    df = pd.DataFrame(rows)
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Dataset & Condition & $\epsilon=10^{-3}$ & best $\epsilon$ & best acc. & gain (pp) \\",
             r"\midrule"]
    for _, r in df.iterrows():
        cond = "clean" if r.noise == "clean" else f"{r.noise} {r.level:g}"
        lines.append(f"{r.dataset} & {cond} & {r.default*100:.2f} & {r.best_reg:g} & {r.best*100:.2f} & "
                     f"{(r.best-r.default)*100:+.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_shrinkage.tex").write_text("\n".join(lines))
    df.to_csv(ec.RESULTS / "shrinkage_best.csv", index=False)


def tab_aug_fixed():
    df = pd.read_csv(ec.RESULTS / "augmentation_fixed.csv")
    lines = [r"\begin{tabular}{cccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Test $\sigma$=0.1} & \multicolumn{2}{c}{Test $\sigma$=0.2} & Test $\sigma$=0.3 \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}",
             r"Train $\sigma$ & PCA & LDA & PCA & LDA & PCA / LDA \\", r"\midrule"]
    for st in [0.0, 0.1, 0.2, 0.3]:
        d = df[df.sigma_train == st].set_index("sigma_test")
        lines.append(f"{st:g} & {d.loc[0.1,'pca30_mean']*100:.1f} & {d.loc[0.1,'lda9_mean']*100:.1f} & "
                     f"{d.loc[0.2,'pca30_mean']*100:.1f} & {d.loc[0.2,'lda9_mean']*100:.1f} & "
                     f"{d.loc[0.3,'pca30_mean']*100:.1f} / {d.loc[0.3,'lda9_mean']*100:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_aug_fixed.tex").write_text("\n".join(lines))


def tab_mlp():
    p = ec.RESULTS / "mlp_baseline.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[~df.dataset.str.startswith("ORL")]  # the ORL MLP collapsed to a constant prediction
    agg = df.groupby(["dataset", "noise", "level", "train_noise"]).acc_1nn.agg(["mean", "std"]).reset_index()
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Dataset & Condition & Train noise & MLP acc. (\%) & \\", r"\midrule"]
    for _, r in agg.iterrows():
        lines.append(f"{r.dataset} & {r.noise} {r.level:g} & {r.train_noise:g} & "
                     f"{r['mean']*100:.2f}$\\pm${r['std']*100:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_mlp.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    tab_cv()
    tab_orl()
    tab_mnist()
    tab_shrinkage()
    tab_aug_fixed()
    tab_mlp()
    print("tables written")
