"""Generate the LaTeX tables of the paper from the CSV results."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = ["Raw (64D)", "PCA-10", "PCA-30", "PCA-95% (29)", "LDA-9", "PCA-30+LDA-9"]
PRETTY = {
    "Raw (64D)": "Raw (64D)", "PCA-10": "PCA-10", "PCA-20": "PCA-20",
    "PCA-30": "PCA-30", "PCA-50": "PCA-50", "PCA-95% (29)": "PCA-95\\% (29)",
    "LDA-9": "LDA-9", "PCA-30+LDA-9": "PCA-30+LDA-9", "PCA-5": "PCA-5",
    "PCA-15": "PCA-15", "PCA-40": "PCA-40", "PCA-95%": "PCA-95\\%",
}


def clean_table():
    df = pd.read_csv(RES / "clean_accuracy.csv")
    df = df.drop_duplicates("method")
    lines = [
        r"\begin{tabular}{lccc}", r"\toprule",
        r"Method & Dim. & 1-NN & 5-NN \\", r"\midrule",
    ]
    order = ["Raw (64D)", "PCA-5", "PCA-10", "PCA-15", "PCA-20", "PCA-30", "PCA-40",
             "PCA-50", "PCA-95% (29)", "LDA-9", "PCA-30+LDA-9"]
    for m in order:
        row = df[df.method == m]
        if row.empty:
            continue
        r = row.iloc[0]
        lines.append(f"{PRETTY.get(m, m)} & {int(r['dim'])} & {r.acc_1nn*100:.2f} & {r.acc_5nn*100:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_clean.tex").write_text("\n".join(lines))


def noise_table(noise, name):
    s = pd.read_csv(RES / "noise_accuracy_summary.csv")
    sub = s[(s.noise == noise) & (s.method.isin(PRIMARY))]
    mean = sub.pivot(index="level", columns="method", values="acc_1nn_mean")[PRIMARY]
    std = sub.pivot(index="level", columns="method", values="acc_1nn_std")[PRIMARY]
    lines = [
        r"\begin{tabular}{l" + "c" * len(PRIMARY) + "}", r"\toprule",
        "Level & " + " & ".join(PRETTY[m] for m in PRIMARY) + r" \\", r"\midrule",
    ]
    for lvl in mean.index:
        cells = []
        for m in PRIMARY:
            mu = mean.loc[lvl, m] * 100
            sd = std.loc[lvl, m] * 100
            cells.append(f"{mu:.1f}" if pd.isna(sd) else f"{mu:.1f}$\\pm${sd:.1f}")
        lines.append(f"{lvl:g} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"tab_{name}.tex").write_text("\n".join(lines))


def ncm_table():
    df = pd.read_csv(RES / "classifier_check.csv")
    labels = {("clean", 0.0): "Clean", ("gaussian", 0.1): r"Gaussian $\sigma$=0.1",
              ("gaussian", 0.2): r"Gaussian $\sigma$=0.2", ("gaussian", 0.3): r"Gaussian $\sigma$=0.3",
              ("saltpepper", 0.2): "S\\&P 0.2"}
    lines = [
        r"\begin{tabular}{llcc}", r"\toprule",
        r"Condition & Representation & 1-NN & NCM \\", r"\midrule",
    ]
    for (noise, lvl), label in labels.items():
        d = df[(df.noise == noise) & (df.level == lvl)]
        first = True
        for _, r in d.iterrows():
            lines.append(f"{label if first else ''} & {PRETTY.get(r.method, r.method)} & {r['1nn']*100:.2f} & {r.ncm*100:.2f} \\\\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (OUT / "tab_ncm.tex").write_text("\n".join(lines))


def augmentation_table():
    df = pd.read_csv(RES / "noise_augmented_training.csv")
    lines = [
        r"\begin{tabular}{cccccc}", r"\toprule",
        r" & \multicolumn{2}{c}{Test $\sigma$=0.1} & \multicolumn{2}{c}{Test $\sigma$=0.2} & Test $\sigma$=0.3 \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}",
        r"Train $\sigma$ & PCA & LDA & PCA & LDA & PCA / LDA \\", r"\midrule",
    ]
    for st in [0.0, 0.1, 0.2]:
        d = df[df.sigma_train == st].set_index("sigma_test")
        p1, l1 = d.loc[0.1, "pca30_1nn"] * 100, d.loc[0.1, "lda9_1nn"] * 100
        p2, l2 = d.loc[0.2, "pca30_1nn"] * 100, d.loc[0.2, "lda9_1nn"] * 100
        p3, l3 = d.loc[0.3, "pca30_1nn"] * 100, d.loc[0.3, "lda9_1nn"] * 100
        lines.append(f"{st:g} & {p1:.1f} & {l1:.1f} & {p2:.1f} & {l2:.1f} & {p3:.1f} / {l3:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_augmentation.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    clean_table()
    noise_table("gaussian", "gaussian")
    noise_table("saltpepper", "saltpepper")
    ncm_table()
    augmentation_table()
    print("tables written to", OUT)
