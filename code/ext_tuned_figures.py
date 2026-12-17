"""Noise figures including LDA with shrinkage selected by inner cross-validation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ext_common as ec

FIG = ec.ROOT / "figures"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "legend.fontsize": 6, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 150, "savefig.bbox": "tight",
})

STYLE = {
    "Raw (64D)": ("Raw (64D)", "#000000", "o", "-"),
    "PCA-30": ("PCA-30", "#2ca02c", "^", "-"),
    "PCA-95% (29)": ("PCA-95%", "#8c564b", "P", "-"),
    "LDA-9": ("LDA-9 ($\\epsilon=10^{-3}$)", "#ff9896", "X", "--"),
    "LDA-9 (CV-tuned)": ("LDA-9 (CV-tuned)", "#d62728", "X", "-"),
    "PCA-30+LDA-9 (CV-tuned)": ("PCA-30+LDA-9 (CV-tuned)", "#ff7f0e", "*", "-"),
}


def plot(noise, methods, fname, title, xlabel="Noise level"):
    base = pd.read_csv(ec.ROOT / "results" / "noise_accuracy_summary.csv")
    tuned = pd.read_csv(ec.RESULTS / "tuned_lda_summary.csv")
    tuned = tuned[tuned.dataset == "UCI-8x8"] if "dataset" in tuned.columns else tuned
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for m in methods:
        if m in STYLE:
            label, color, marker, ls = STYLE[m]
            if m in tuned.method.unique():
                d = tuned[(tuned.noise == noise) & (tuned.method == m)].sort_values("level")
                mu, sd = d["mean"], d["std"].fillna(0)
            else:
                d = base[(base.noise == noise) & (base.method == m)].sort_values("level")
                mu, sd = d.acc_1nn_mean, d.acc_1nn_std.fillna(0)
            ax.errorbar(d.level, mu * 100, yerr=sd * 100, color=color, marker=marker, ms=2.8, lw=1,
                        ls=ls, capsize=1.2, elinewidth=.5, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("1-NN accuracy (%)")
    ax.set_title(title)
    ax.grid(alpha=.25, lw=.4)
    ax.legend(frameon=False, ncol=2, loc="lower left")
    fig.savefig(FIG / fname)
    plt.close(fig)


def main():
    methods = ["Raw (64D)", "PCA-30", "PCA-95% (29)", "LDA-9", "LDA-9 (CV-tuned)", "PCA-30+LDA-9 (CV-tuned)"]
    plot("gaussian", methods, "fig_accuracy_gaussian.pdf", "Additive Gaussian noise")
    plot("saltpepper", methods, "fig_accuracy_saltpepper.pdf", "Salt-and-pepper noise")
    plot("uniform", methods, "fig_accuracy_uniform.pdf", "Uniform noise")
    plot("dropout", methods, "fig_accuracy_dropout.pdf", "Pixel dropout")

    # combined uniform/dropout panel as before
    base = pd.read_csv(ec.ROOT / "results" / "noise_accuracy_summary.csv")
    tuned = pd.read_csv(ec.RESULTS / "tuned_lda_summary.csv")
    tuned = tuned[tuned.dataset == "UCI-8x8"] if "dataset" in tuned.columns else tuned
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.1))
    for ax, noise, title in [(axes[0], "uniform", "Uniform noise"), (axes[1], "dropout", "Pixel dropout")]:
        for m in methods:
            if m not in STYLE:
                continue
            label, color, marker, ls = STYLE[m]
            if m in tuned.method.unique():
                d = tuned[(tuned.noise == noise) & (tuned.method == m)].sort_values("level")
                mu, sd = d["mean"], d["std"].fillna(0)
            else:
                d = base[(base.noise == noise) & (base.method == m)].sort_values("level")
                mu, sd = d.acc_1nn_mean, d.acc_1nn_std.fillna(0)
            ax.errorbar(d.level, mu * 100, yerr=sd * 100, color=color, marker=marker, ms=2.3, lw=1,
                        ls=ls, capsize=1.0, elinewidth=.5, label=label)
        ax.set_xlabel("Noise level")
        ax.set_ylabel("1-NN accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=.25, lw=.4)
    axes[1].legend(frameon=False, ncol=2, fontsize=5.5, loc="lower left")
    fig.savefig(FIG / "fig_accuracy_uniform_dropout.pdf")
    plt.close(fig)
    print("figures updated")


if __name__ == "__main__":
    main()
