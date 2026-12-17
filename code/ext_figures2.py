"""Figures for the revised analyses (fixed augmentation, repeated class-wise,
energy-matched comparison, NCM/whitened classifiers)."""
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
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def fig_augmentation_fixed():
    df = pd.read_csv(ec.RESULTS / "augmentation_fixed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.1))
    for ax, col, std, title in [(axes[0], "pca30_mean", "pca30_std", "PCA-30"),
                                (axes[1], "lda9_mean", "lda9_std", "LDA-9")]:
        for st, ls in [(0.0, "-"), (0.1, "--"), (0.2, ":")]:
            d = df[df.sigma_train == st].sort_values("sigma_test")
            ax.errorbar(d.sigma_test, d[col] * 100, yerr=d[std] * 100, marker="o", ms=2.5, lw=1,
                        ls=ls, capsize=1.2, label=rf"train $\sigma$={st}")
        ax.set_xlabel(r"Test noise $\sigma$")
        ax.set_ylabel("1-NN accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=.25, lw=.4)
        ax.legend(frameon=False, fontsize=6)
    fig.savefig(FIG / "fig_augmentation_fixed.pdf")
    plt.close(fig)


def fig_classwise_fixed():
    df = pd.read_csv(ec.RESULTS / "classwise_lda_mean.csv")
    piv = df.pivot(index="digit", columns="sigma", values="mean") * 100
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    im = ax.imshow(piv.values, cmap="RdYlGn", vmin=30, vmax=100, aspect="auto")
    ax.set_xticks(range(len(piv.columns)), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [str(i) for i in piv.index])
    ax.set_xlabel(r"Gaussian noise $\sigma$")
    ax.set_ylabel("Digit class")
    ax.set_title("LDA-9 class-wise accuracy (%), mean of 10 runs")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.0f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.03)
    fig.savefig(FIG / "fig_classwise_fixed.pdf")
    plt.close(fig)


def fig_energy():
    energy = pd.read_csv(ec.RESULTS / "corruption_energy.csv")
    acc = pd.read_csv(ec.ROOT / "results" / "noise_accuracy_summary.csv")
    methods = ["Raw (64D)", "PCA-30", "LDA-9"]
    colors = {"Raw (64D)": "#000000", "PCA-30": "#2ca02c", "LDA-9": "#d62728"}
    markers = {"gaussian": "o", "saltpepper": "s", "uniform": "^", "dropout": "D"}
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2), sharey=True)
    for ax, m in zip(axes, methods):
        for noise in ["gaussian", "saltpepper", "uniform", "dropout"]:
            e = energy[energy.noise == noise].set_index("level").mse
            a = acc[(acc.noise == noise) & (acc.method == m)].set_index("level").acc_1nn_mean
            common = e.index.intersection(a.index)
            ax.plot(e.loc[common] * 1000, a.loc[common] * 100, marker=markers[noise], ms=2.5, lw=1,
                    color=colors[m], ls={"gaussian": "-", "saltpepper": "--", "uniform": ":", "dropout": "-."}[noise],
                    label=noise if m == methods[0] else None)
        ax.set_xlabel("Corruption MSE ($\\times10^{-3}$)")
        ax.set_title({"Raw (64D)": "Raw", "PCA-30": "PCA-30", "LDA-9": "LDA-9"}[m])
        ax.grid(alpha=.25, lw=.4)
    axes[0].set_ylabel("1-NN accuracy (%)")
    axes[0].legend(frameon=False, fontsize=6)
    fig.savefig(FIG / "fig_energy.pdf")
    plt.close(fig)


def fig_ncm():
    p = ec.RESULTS / "classifier_revision.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    sub = df[(df.noise == "gaussian") & (df.method == "LDA-9")]
    agg = sub.groupby("level")[["acc_1nn", "acc_ncm", "acc_whitened_1nn"]].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    xs = agg.index.values
    for col, label, color in [("acc_1nn", "1-NN (LDA space)", "#d62728"),
                              ("acc_ncm", "nearest class mean", "#1f77b4"),
                              ("acc_whitened_1nn", "whitened 1-NN", "#2ca02c")]:
        mu = agg[(col, "mean")].values * 100
        sd = agg[(col, "std")].fillna(0).values * 100
        ax.errorbar(xs, mu, yerr=sd, marker="o", ms=2.5, lw=1, capsize=1.2, color=color, label=label)
    ax.set_xlabel(r"Gaussian noise $\sigma$")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("LDA-9 under three classifiers")
    ax.grid(alpha=.25, lw=.4)
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(FIG / "fig_ncm.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_augmentation_fixed()
    fig_classwise_fixed()
    fig_energy()
    fig_ncm()
    print("revision figures written")
