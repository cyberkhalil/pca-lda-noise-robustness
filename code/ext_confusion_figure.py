"""Confusion matrices of PCA-30 and LDA-9 under Gaussian noise."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ext_common as ec

FIG = ec.ROOT / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "figure.dpi": 150, "savefig.bbox": "tight"})


def main():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    for ax, name, title in [(axes[0], "PCA_30", "PCA-30"), (axes[1], "LDA_9", "LDA-9")]:
        c = pd.read_csv(ec.RESULTS / f"confusion_{name}_g03.csv", index_col=0).values
        im = ax.imshow(c, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xlabel("Predicted digit"); ax.set_ylabel("True digit")
        ax.set_title(f"{title} at $\\sigma=0.3$")
        for i in range(10):
            for j in range(10):
                if c[i, j] >= 5:
                    ax.text(j, i, f"{c[i, j]:.0f}", ha="center", va="center", fontsize=5,
                            color="white" if c[i, j] > 55 else "black")
    fig.colorbar(im, ax=axes, fraction=.03, pad=.02, label="Recall (%)")
    fig.savefig(FIG / "fig_confusion.pdf")
    plt.close(fig)
    print("written fig_confusion.pdf")


if __name__ == "__main__":
    main()
