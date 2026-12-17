"""Generate every figure of the paper from the CSV files in results/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

COLORS = {
    "Raw (64D)": "#000000",
    "PCA-10": "#1f77b4",
    "PCA-20": "#17becf",
    "PCA-30": "#2ca02c",
    "PCA-50": "#9467bd",
    "PCA-95% (29)": "#8c564b",
    "LDA-9": "#d62728",
    "PCA-30+LDA-9": "#ff7f0e",
}
MARKERS = {"Raw (64D)": "o", "PCA-10": "s", "PCA-20": "D", "PCA-30": "^",
           "PCA-50": "v", "PCA-95% (29)": "P", "LDA-9": "X", "PCA-30+LDA-9": "*"}
PRIMARY = ["Raw (64D)", "PCA-10", "PCA-30", "PCA-95% (29)", "LDA-9", "PCA-30+LDA-9"]


def load_optdigits():
    def read(path):
        arr = np.loadtxt(path, delimiter=",", dtype=np.int64)
        return arr[:, :64].astype(float) / 16.0, arr[:, 64]
    return read(ROOT / "data" / "optdigits.tra"), read(ROOT / "data" / "optdigits.tes")


def fig_samples():
    (Xtr, ytr), (Xte, yte) = load_optdigits()
    rng = np.random.default_rng(3)
    cols = [
        ("Clean", lambda X: X),
        (r"Gaussian $\sigma$=0.2", lambda X: np.clip(X + rng.normal(0, .2, X.shape), 0, 1)),
        ("Salt & pepper 0.2", None),
        ("Dropout 0.3", None),
        ("Uniform 0.3", None),
    ]
    digits = [0, 3, 5, 7]
    fig, axes = plt.subplots(len(digits), len(cols), figsize=(5.2, 3.3))
    for i, d in enumerate(digits):
        idx = np.where(yte == d)[0][0]
        x = Xte[idx]
        sp = x.copy(); mask = rng.random(x.shape) < 0.2
        sp[mask] = np.where(rng.random(mask.sum()) < .5, 0, 1)
        dr = x.copy(); dr[rng.random(x.shape) < 0.3] = 0
        un = np.clip(x + rng.uniform(-.3, .3, x.shape), 0, 1)
        imgs = [x, np.clip(x + rng.normal(0, .2, x.shape), 0, 1), sp, dr, un]
        for j, (title, img) in enumerate(zip([c[0] for c in cols], imgs)):
            ax = axes[i, j]
            ax.imshow(img.reshape(8, 8), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=7)
            if j == 0:
                ax.set_ylabel(f"digit {d}", fontsize=7)
    fig.savefig(FIG / "fig_samples.pdf")
    plt.close(fig)


def fig_scree():
    scree = pd.read_csv(RES / "pca_scree.csv")
    lda = pd.read_csv(RES / "lda_spectrum.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.0))
    ax = axes[0]
    ax.plot(scree.component, scree.explained_ratio * 100, color="#1f77b4", lw=1)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_title("PCA eigenspectrum")
    ax2 = ax.twinx()
    ax2.plot(scree.component, scree.cumulative_ratio * 100, color="#d62728", lw=1, ls="--")
    ax2.axhline(95, color="#d62728", lw=.6, ls=":")
    ax2.set_ylabel("Cumulative (%)", color="#d62728")
    ax2.tick_params(axis="y", colors="#d62728")
    ax.axvline(29, color="gray", lw=.6, ls=":")
    ax.text(30, 20, "29 comps = 95%", fontsize=6, color="gray")
    ax = axes[1]
    ax.bar(lda.component, lda.explained_ratio * 100, color="#d62728", width=.6)
    ax.set_xlabel("LDA discriminant")
    ax.set_ylabel("Normalised eigenvalue (%)")
    ax.set_title("LDA spectrum (9 discriminants)")
    fig.savefig(FIG / "fig_scree.pdf")
    plt.close(fig)


def _acc_figure(noise_name, fname, title, summary):
    sub = summary[summary.noise == noise_name]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for m in PRIMARY:
        d = sub[sub.method == m].sort_values("level")
        if d.empty:
            continue
        ax.errorbar(d.level, d.acc_1nn_mean * 100, yerr=d.acc_1nn_std.fillna(0) * 100,
                    color=COLORS.get(m), marker=MARKERS.get(m, "o"), ms=3, lw=1,
                    capsize=1.5, elinewidth=.6, label=m)
    ax.set_xlabel("Noise level")
    ax.set_ylabel("1-NN accuracy (%)")
    ax.set_title(title)
    ax.grid(alpha=.25, lw=.4)
    ax.legend(frameon=False, ncol=2, loc="lower left")
    fig.savefig(FIG / fname)
    plt.close(fig)


def fig_accuracy(summary):
    _acc_figure("gaussian", "fig_accuracy_gaussian.pdf", "Additive Gaussian noise", summary)
    _acc_figure("saltpepper", "fig_accuracy_saltpepper.pdf", "Salt-and-pepper noise", summary)
    unif = summary[summary.noise == "uniform"]
    drop = summary[summary.noise == "dropout"]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.1))
    for ax, sub, title in [(axes[0], unif, "Uniform noise"), (axes[1], drop, "Pixel dropout")]:
        for m in PRIMARY:
            d = sub[sub.method == m].sort_values("level")
            if d.empty:
                continue
            ax.errorbar(d.level, d.acc_1nn_mean * 100, yerr=d.acc_1nn_std.fillna(0) * 100,
                        color=COLORS.get(m), marker=MARKERS.get(m, "o"), ms=2.5, lw=1,
                        capsize=1.2, elinewidth=.5, label=m)
        ax.set_xlabel("Noise level")
        ax.set_ylabel("1-NN accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=.25, lw=.4)
    axes[1].legend(frameon=False, ncol=2, fontsize=6, loc="lower left")
    fig.savefig(FIG / "fig_accuracy_uniform_dropout.pdf")
    plt.close(fig)


def fig_components():
    df = pd.read_csv(RES / "component_sweep.csv")
    agg = df.groupby(["noise", "level", "method"]).acc_1nn.agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.1))
    for ax, noise, title in [(axes[0], "gaussian", "Gaussian noise"), (axes[1], "saltpepper", "Salt & pepper")]:
        for level, ls in [(0.1, "-"), (0.2, "--")]:
            d = agg[(agg.noise == noise) & (agg.level == level)]
            xs, ys = [], []
            for _, row in d.iterrows():
                m = row.method
                if m.startswith("PCA-") and m != "PCA-95%":
                    xs.append(int(m.split("-")[1])); ys.append(row["mean"] * 100)
            order = np.argsort(xs)
            xs, ys = np.array(xs)[order], np.array(ys)[order]
            ax.plot(xs, ys, marker="o", ms=2.5, lw=1, ls=ls, label=f"level {level}")
            lda = d[d.method == "LDA-9"]["mean"]
            if len(lda):
                ax.axhline(lda.values[0] * 100, color="#d62728", lw=.8, ls=":", label="LDA-9" if level == 0.1 else None)
        ax.set_xlabel("Number of PCA components")
        ax.set_ylabel("1-NN accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=.25, lw=.4)
        ax.legend(frameon=False, fontsize=6)
    fig.savefig(FIG / "fig_components.pdf")
    plt.close(fig)


def fig_reconstruction():
    df = pd.read_csv(RES / "reconstruction_error.csv")
    fig, ax = plt.subplots(figsize=(3.2, 2.1))
    for m, g in df.groupby("n_components"):
        ax.plot(g.sigma, g.mse, marker="o", ms=2.5, lw=1, label=f"{m} comps")
    ax.set_yscale("log")
    ax.set_xlabel(r"Gaussian noise $\sigma$")
    ax.set_ylabel("Reconstruction MSE")
    ax.grid(alpha=.25, lw=.4)
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(FIG / "fig_reconstruction.pdf")
    plt.close(fig)


def fig_augmentation():
    df = pd.read_csv(RES / "noise_augmented_training.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.1))
    for ax, col, title in [(axes[0], "pca30_1nn", "PCA-30"), (axes[1], "lda9_1nn", "LDA-9")]:
        for st, ls in [(0.0, "-"), (0.1, "--"), (0.2, ":")]:
            d = df[df.sigma_train == st].sort_values("sigma_test")
            ax.plot(d.sigma_test, d[col] * 100, marker="o", ms=2.5, lw=1, ls=ls, label=rf"train $\sigma$={st}")
        ax.set_xlabel(r"Test noise $\sigma$")
        ax.set_ylabel("1-NN accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=.25, lw=.4)
        ax.legend(frameon=False, fontsize=6)
    fig.savefig(FIG / "fig_augmentation.pdf")
    plt.close(fig)


def fig_classwise():
    df = pd.read_csv(RES / "classwise_lda.csv")
    piv = df.pivot(index="digit", columns="sigma", values="accuracy") * 100
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    im = ax.imshow(piv.values, cmap="RdYlGn", vmin=40, vmax=100, aspect="auto")
    ax.set_xticks(range(len(piv.columns)), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [str(i) for i in piv.index])
    ax.set_xlabel(r"Gaussian noise $\sigma$")
    ax.set_ylabel("Digit class")
    ax.set_title("LDA-9 class-wise accuracy (%)")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.0f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
    fig.savefig(FIG / "fig_classwise.pdf")
    plt.close(fig)


def main():
    fig_samples()
    fig_scree()
    summary = pd.read_csv(RES / "noise_accuracy_summary.csv")
    fig_accuracy(summary)
    fig_components()
    fig_reconstruction()
    fig_augmentation()
    fig_classwise()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
