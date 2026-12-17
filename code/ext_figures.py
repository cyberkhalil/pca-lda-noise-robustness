"""Figures for the extended experiments."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ext_common as ec

FIG = ec.ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def fig_shrinkage():
    s = pd.read_csv(ec.RESULTS / "lda_shrinkage_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.15))
    for ax, ds, title in [(axes[0], "UCI-8x8", "UCI digits (PCA-30 $\\to$ LDA-9)"),
                          (axes[1], "ORL-faces", "ORL faces (PCA-100 $\\to$ LDA-39)")]:
        d = s[s.dataset == ds]
        for (noise, level), g in d.groupby(["noise", "level"]):
            if noise == "clean":
                label, ls, color = "clean", "-", "#000000"
            elif noise == "gaussian":
                label, ls, color = f"Gaussian {level:g}", "--", "#1f77b4"
            else:
                label, ls, color = f"S\\&P {level:g}", ":", "#d62728"
            g = g.sort_values("reg")
            ax.plot(g.reg, g["mean"] * 100, marker="o", ms=2.5, lw=1, ls=ls, color=color, label=label)
        ax.set_xscale("log")
        ax.set_xlabel("Shrinkage parameter $\\epsilon$")
        ax.set_ylabel("1-NN accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=.25, lw=.4)
        ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.savefig(FIG / "fig_shrinkage.pdf")
    plt.close(fig)


def fig_noise_propagation():
    d = pd.read_csv(ec.RESULTS / "noise_propagation.csv")
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    for sigma, marker in [(0.0, "o"), (0.1, "s"), (0.2, "^"), (0.3, "D")]:
        g = d[d.sigma == sigma]
        ax.plot(g.discriminant, g.fisher_ratio, marker=marker, ms=3, lw=1,
                label="clean" if sigma == 0 else rf"$\sigma$={sigma:g}")
    ax.set_xlabel("LDA discriminant")
    ax.set_ylabel("Fisher ratio $J_k$")
    ax.set_xticks(range(1, 10))
    ax.grid(alpha=.25, lw=.4)
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(FIG / "fig_noise_propagation.pdf")
    plt.close(fig)


def fig_orl():
    s = pd.read_csv(ec.RESULTS / "orl_accuracy_summary.csv")
    keep = {"Raw (10304D)": "Raw (10304D)", "PCA-50": "PCA-50", "PCA-100": "PCA-100",
            "PCA-100+LDA-39": "PCA-100+LDA-39"}
    colors = {"Raw (10304D)": "#000000", "PCA-50": "#2ca02c", "PCA-100": "#1f77b4",
              "PCA-100+LDA-39": "#d62728"}
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.1))
    for ax, noise, title in [(axes[0], "gaussian", "Gaussian noise"), (axes[1], "saltpepper", "Salt \\& pepper")]:
        sub = s[(s.noise == noise) & s.method.isin(keep)]
        for m in keep:
            g = sub[sub.method == m].sort_values("level")
            ax.errorbar(g.level, g["mean"] * 100, yerr=g["std"].fillna(0) * 100, marker="o", ms=3, lw=1,
                        capsize=1.5, color=colors[m], label=keep[m])
        ax.set_xlabel("Noise level")
        ax.set_ylabel("1-NN accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=.25, lw=.4)
    axes[0].legend(frameon=False, fontsize=6)
    fig.savefig(FIG / "fig_orl.pdf")
    plt.close(fig)


def fig_mnist():
    p = ec.RESULTS / "mnist_accuracy_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    methods = [m for m in ["Raw (784D)", "PCA-50", "PCA-100", "PCA-200", "LDA-9", "PCA-100+LDA-9"] if m in set(s.method)]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.1))
    for ax, noise, title in [(axes[0], "gaussian", "Gaussian noise"), (axes[1], "saltpepper", "Salt \\& pepper")]:
        sub = s[(s.noise == noise) & s.method.isin(methods)]
        for m in methods:
            g = sub[sub.method == m].sort_values("level")
            ax.errorbar(g.level, g["mean"] * 100, yerr=g["std"].fillna(0) * 100, marker="o", ms=2.5, lw=1,
                        capsize=1.2, label=m)
        ax.set_xlabel("Noise level")
        ax.set_ylabel("1-NN accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=.25, lw=.4)
    axes[0].legend(frameon=False, fontsize=5.5, ncol=2)
    fig.savefig(FIG / "fig_mnist.pdf")
    plt.close(fig)


def fig_cv():
    p = ec.RESULTS / "cv_accuracy_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    levels = [("clean", 0.0), ("gaussian", 0.3), ("saltpepper", 0.2)]
    methods = ["Raw (64D)", "PCA-30", "PCA-95% (29)", "LDA-9", "PCA-30+LDA-9"]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    width = 0.16
    for i, (noise, level) in enumerate(levels):
        for j, m in enumerate(methods):
            row = s[(s.noise == noise) & (s.level == level) & (s.method == m)]
            if row.empty:
                continue
            x = i + (j - 2) * width
            ax.bar(x, row["mean"].values[0] * 100, width=width, yerr=row["std"].values[0] * 100,
                   capsize=1.2, error_kw={"lw": .6}, label=m if i == 0 else None)
    ax.set_xticks(range(len(levels)), ["clean", "Gaussian 0.3", "S\\&P 0.2"])
    ax.set_ylabel("5-fold CV accuracy (%)")
    ax.set_ylim(40, 102)
    ax.grid(alpha=.25, axis="y", lw=.4)
    ax.legend(frameon=False, fontsize=5.5, ncol=3, loc="lower left")
    fig.savefig(FIG / "fig_cv.pdf")
    plt.close(fig)


def main():
    fig_shrinkage()
    fig_noise_propagation()
    fig_orl()
    fig_mnist()
    fig_cv()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
