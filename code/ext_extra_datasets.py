"""Extra datasets for the PCA/LDA robustness study: USPS and Fashion-MNIST.

USPS uses the full official split (7291 train / 2007 test, 16x16 pixels,
libsvm format, values in [-1, 1] rescaled to [0, 1]).
Fashion-MNIST uses balanced subsets (10,000 train / 2,000 test) drawn with
exactly the same logic and seed as load_mnist.

Methods: Raw, PCA-95%, PCA-30 (USPS) / PCA-100 (Fashion), LDA-9 with the
shrinkage chosen by 5-fold inner CV on the clean training set (select_reg from
ext_tuned_lda), and PCA+LDA.  Noise: Gaussian 0.1/0.2/0.3 and salt-and-pepper
0.1/0.2, 10 repeats, paired realisations shared by all methods.
"""
import bz2

import numpy as np
import pandas as pd

import ext_common as ec
from ext_tuned_lda import select_reg

N_REP = 10
SEED = {"usps": 42, "fashion": 21}
LEVELS = [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2), ("gaussian", 0.3),
          ("saltpepper", 0.1), ("saltpepper", 0.2)]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_usps():
    """Official USPS split in libsvm format: label idx:value ... (256 features)."""
    def read(path):
        X, y = [], []
        with bz2.open(path, "rt") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                y.append(int(parts[0]) % 10)  # USPS labels 1..10, 10 = digit 0
                row = np.zeros(256)
                for tok in parts[1:]:
                    idx, val = tok.split(":")
                    row[int(idx) - 1] = float(val)
                X.append(row)
        return np.asarray(X), np.asarray(y, dtype=np.int64)

    Xtr, ytr = read(ec.EXTRA / "usps" / "usps.bz2")
    Xte, yte = read(ec.EXTRA / "usps" / "usps.t.bz2")
    # USPS pixels live in [-1, 1]; shift to [0, 1] like every other dataset
    return np.clip((Xtr + 1.0) / 2.0, 0, 1), ytr, np.clip((Xte + 1.0) / 2.0, 0, 1), yte


def load_fashion(n_train=10000, n_test=2000, seed=0):
    """Balanced Fashion-MNIST subsets, same logic/seed as ext_common.load_mnist."""
    base = ec.EXTRA / "fashion"
    Xtr = ec._read_idx(base / "train-images-idx3-ubyte.gz").reshape(-1, 784)
    ytr = ec._read_idx(base / "train-labels-idx1-ubyte.gz")
    Xte = ec._read_idx(base / "t10k-images-idx3-ubyte.gz").reshape(-1, 784)
    yte = ec._read_idx(base / "t10k-labels-idx1-ubyte.gz")
    rng = np.random.default_rng(seed)

    def balanced_subset(X, y, n):
        idx = []
        per = n // 10
        for c in range(10):
            pool = np.where(y == c)[0]
            idx.append(rng.choice(pool, size=per, replace=False))
        idx = np.concatenate(idx)
        rng.shuffle(idx)
        return X[idx].astype(np.float64) / 255.0, y[idx].astype(np.int64)

    Xtr, ytr = balanced_subset(Xtr, ytr, n_train)
    Xte, yte = balanced_subset(Xte, yte, n_test)
    return Xtr, ytr, Xte, yte


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
def build_methods(Xtr, ytr, n_pca):
    p95 = ec.PCA(0.95).fit(Xtr)
    pN = ec.PCA(n_pca).fit(Xtr)
    Ztr = pN.transform(Xtr)
    reg_raw, means_raw = select_reg(Xtr, ytr, seed=0)
    reg_pca, means_pca = select_reg(Ztr, ytr, seed=0)
    print(f"  CV reg raw={reg_raw}  PCA-{n_pca}={reg_pca}", flush=True)
    print("  raw CV:", {k: round(v, 4) for k, v in means_raw.items()}, flush=True)
    print(f"  PCA-{n_pca} CV:", {k: round(v, 4) for k, v in means_pca.items()}, flush=True)
    lda_raw = ec.LDA(reg=reg_raw).fit(Xtr, ytr)
    lda_pca = ec.LDA(reg=reg_pca).fit(Ztr, ytr)
    methods = {
        f"Raw ({Xtr.shape[1]}D)": lambda X: X,
        f"PCA-95% ({p95.n_components_})": p95.transform,
        f"PCA-{n_pca}": pN.transform,
        "LDA-9 (CV-tuned)": lda_raw.transform,
        f"PCA-{n_pca}+LDA-9 (CV-tuned)": lambda X: lda_pca.transform(pN.transform(X)),
    }
    return methods, {"reg_raw": reg_raw, "reg_pca": reg_pca, "pca95_dim": p95.n_components_}


def run_dataset(name, Xtr, ytr, Xte, yte, n_pca):
    print(f"[{name}] train {Xtr.shape} test {Xte.shape} classes {np.unique(ytr)}", flush=True)
    methods, info = build_methods(Xtr, ytr, n_pca)
    print("  methods:", list(methods), flush=True)
    rows = []
    seeds = np.random.default_rng(SEED[name]).integers(0, 2 ** 31 - 1, size=(len(LEVELS), N_REP))
    for li, (noise, level) in enumerate(LEVELS):
        for rep in range(1 if level == 0 else N_REP):
            rng = np.random.default_rng(int(seeds[li, rep]))
            Xn = Xte.copy() if level == 0 else ec.NOISE[noise](Xte, level, rng)
            for mname, proj in methods.items():
                acc = ec.knn_accuracy_multi(proj(Xtr), ytr, proj(Xn), yte, ks=(1,))[1]
                rows.append({"noise": noise, "level": level, "repeat": rep,
                             "method": mname, "acc_1nn": acc})
        print(f"  done {noise} {level}", flush=True)
    df = pd.DataFrame(rows)
    agg = df.groupby(["noise", "level", "method"]).acc_1nn.agg(["mean", "std"]).reset_index()
    agg.to_csv(ec.RESULTS / f"{name}_summary.csv", index=False)
    print(agg.pivot_table(index="level", columns="method", values="mean").mul(100).round(2).to_string(), flush=True)
    return info


def main():
    info = []
    u = run_dataset("usps", *load_usps(), n_pca=30)
    info.append({"dataset": "USPS-16x16", **u})
    f = run_dataset("fashion", *load_fashion(), n_pca=100)
    info.append({"dataset": "Fashion-MNIST-28x28", **f})
    print(pd.DataFrame(info).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
