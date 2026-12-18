"""Generate the LaTeX tables of the extended experiments from the result CSVs."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_ext"
TAB = ROOT / "paper" / "tables"


def pct(v, nd=1):
    return f"{100 * v:.{nd}f}"


def write(name, lines):
    (TAB / name).write_text("\n".join(lines) + "\n")
    print("wrote", name)


def sensor():
    df = pd.read_csv(RES / "sensor_noise.csv")
    configs = [("FW4000_read0.005", "High light"),
               ("FW1000_read0.01", "Mid light"),
               ("FW250_read0.02", "Low light"),
               ("FW1000_read0.01_jpeg90", "Mid light, JPEG $q=90$")]
    methods = ["Raw (64D)", "PCA-30", "LDA-9", "PCA-30+LDA-9"]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Setting & $\sigma_{\mathrm{eff}}$ & Raw & PCA-30 & LDA-9 & PCA-30+LDA-9 \\", r"\midrule"]
    for cfg, label in configs:
        d = df[df.config == cfg]
        eff = d.eff_sigma.iloc[0]
        vals = [pct(d[d.method == m].acc_mean.iloc[0]) for m in methods]
        lines.append(f"{label} & {eff:.3f} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_sensor.tex", lines)


def mnistc():
    df = pd.read_csv(RES / "mnist_c.csv")
    methods = [("Raw (784D)", "Raw"), ("PCA-100", "PCA-100"),
               ("LDA-9 (reg=3.0)", "LDA-9"), ("PCA-100+LDA-9 (reg=0.3)", "PCA+LDA")]
    order = sorted(df.corruption.unique())
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Corruption & Raw & PCA-100 & LDA-9 (r=3) & PCA+LDA (r=0.3) \\", r"\midrule"]
    for c in order:
        d = df[df.corruption == c]
        vals = [pct(d[d.method == m].acc.iloc[0]) for m, _ in methods]
        lines.append(c.replace("_", r"\_") + " & " + " & ".join(vals) + r" \\")
    lines.append(r"\midrule")
    means = [pct(df[df.method == m].acc.mean()) for m, _ in methods]
    lines.append(r"\textbf{Mean} & " + " & ".join(means) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_mnistc.tex", lines)


def extra_data():
    frames = []
    for name, dataset, pca in [("usps_summary.csv", "USPS", "PCA-30"),
                               ("fashion_summary.csv", "Fashion", "PCA-100"),
                               ("yale_summary.csv", "Yale", "PCA-30"),
                               ("svhn_summary.csv", "SVHN", "PCA-100"),
                               ("ubiris_summary.csv", "UBIRIS", "PCA-100")]:
        d = pd.read_csv(RES / name)
        d["dataset"] = dataset
        d["pca"] = pca
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    levels = [("clean", 0.0, "Clean"), ("gaussian", 0.2, "Gaussian 0.2"),
              ("gaussian", 0.3, "Gaussian 0.3"), ("saltpepper", 0.2, "S\\&P 0.2")]
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Data & Condition & Raw & PCA & LDA \\", r"\midrule"]
    for dataset in ["USPS", "Fashion", "Yale", "SVHN", "UBIRIS"]:
        for noise, level, label in levels:
            d = df[(df.dataset == dataset) & (df.noise == noise)]
            d = d[d.level.round(2) == level]
            if d.empty:
                continue
            pca = d.pca.iloc[0]
            lda = d[d.method.str.startswith("LDA")]["mean"].iloc[0]
            raw = d[d.method.str.startswith("Raw")]["mean"].iloc[0]
            pv = d[d.method == pca]["mean"].iloc[0]
            lines.append(f"{dataset} & {label} & {pct(raw)} & {pct(pv)} & {pct(lda)} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    write("tab_extra_data.tex", lines)


def stats_strong():
    df = pd.read_csv(RES / "stats_strong.csv")
    keep = ((df.dataset == "UCI-8x8") & (((df.noise == "gaussian") & df.level.isin([0.05, 0.1, 0.2, 0.3])) | ((df.noise == "saltpepper") & (df.level == 0.2))))
    keep |= ((df.dataset == "ORL-faces") & (((df.noise == "clean")) | ((df.noise == "gaussian") & df.level.isin([0.1, 0.2])) | ((df.noise == "saltpepper") & (df.level == 0.2))))
    d = df[keep]
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Data & Condition & $\Delta$ (pp) & 95\% CI & Cliff's $\delta$ & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for _, r in d.iterrows():
        cond = "clean" if r.noise == "clean" else f"{r.noise} {r.level:g}"
        delta = "1.00" if r.cliffs_delta == 1 else (f"{r.cliffs_delta:.2f}")
        p = r.p_holm
        ptxt = "$<0.001$" if p < 0.001 else f"{p:.3f}"
        lines.append(f"{r.dataset.split('-')[0]} & {cond} & {r.mean_diff_pp:+.2f} & "
                     f"[{r.ci_lo_pp:+.2f}, {r.ci_hi_pp:+.2f}] & {delta} & {ptxt} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_stats_strong.tex", lines)


def baselines():
    df = pd.read_csv(RES / "baselines_extra.csv")
    specs = {"UCI-8x8": [0.2, 0.3], "MNIST-28x28": [0.3, 0.5], "ORL-faces": [0.2, 0.3]}
    methods = [("DAE", "DAE"), ("DAE (PCA-100)", "DAE"), ("KPCA-RBF (Nyström)", "Kernel PCA"), ("RDA (CV)", "RDA"), ("RDA (CV, PCA-100)", "RDA")]
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Data & Method & Clean & Moderate & Strong \\", r"\midrule"]
    for ds, (mid, high) in specs.items():
        lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{ds.split('-')[0]} ($\sigma={mid:g}$ / ${high:g}$)}}}} \\")
        for m, label in methods:
            d = df[(df.dataset == ds) & (df.method == m)]
            if d.empty:
                continue
            def get(level):
                r = d[(d.noise == "gaussian") & (d.level.round(2) == level)]
                return pct(r.acc_mean.iloc[0]) if not r.empty else "--"
            clean = pct(d[d.level == 0].acc_mean.iloc[0])
            lines.append(f" & {label} & {clean} & {get(mid)} & {get(high)} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    write("tab_baselines_extra.tex", lines)


def real_degradations():
    df = pd.read_csv(RES / "real_degradations.csv")
    mapping = {"UCI-8x8": [("Raw (64D)", "Raw"), ("PCA-30", "PCA-30"), ("LDA-9", "LDA-9")],
               "ORL-faces": [("Raw", "Raw"), ("PCA-100", "PCA-100"), ("PCA-100+LDA-39", "LDA-39")]}
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Data & Degradation & Raw & PCA & LDA \\", r"\midrule"]
    for ds, methods in mapping.items():
        sub = df[df.dataset == ds]
        first = True
        for cond in sub.condition.unique():
            cells = [ds.split("-")[0] if first else "", cond.replace("&", r"\&")]
            for m, _ in methods:
                v = sub[(sub.condition == cond) & (sub.method == m)].acc_1nn
                cells.append(pct(v.iloc[0]) if not v.empty else "--")
            lines.append(" & ".join(cells) + r" \\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    write("tab_real.tex", lines)


def noisy_eps():
    df = pd.read_csv(RES / "noisy_eps.csv")
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r"Data & $\sigma$ & $\epsilon_{\mathrm{clean}}$ & $\epsilon_{\mathrm{noisy}}$ & $\epsilon_{\mathrm{oracle}}$ & acc. clean & acc. noisy & acc. oracle \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{r.dataset} & {r.sigma:g} & {r.eps_clean:g} & {r.eps_noisy:g} & "
                     f"{r.eps_oracle:g} & {pct(r.acc_clean, 2)} & {pct(r.acc_noisy, 2)} & "
                     f"{pct(r.acc_oracle, 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_noisy_eps.tex", lines)


if __name__ == "__main__":
    sensor()
    real_degradations()
    mnistc()
    extra_data()
    stats_strong()
    baselines()
    noisy_eps()
