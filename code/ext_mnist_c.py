"""MNIST-C (Mu & Gilmer, 2019, arXiv:1906.02337): the 15 standard published
corruptions of MNIST, used as an external robustness reference.

The clean training set and the corrupted test set are exactly the subsets used
by every other experiment, i.e. ext_common.load_mnist(10000, 2000, seed=0).
The subset logic is replicated verbatim here (while also returning the selected
indices) so that the corrupted images of MNIST-C can be indexed with the same
row order, and the identity corruption is checked against the shared loader.

Methods (reg values selected by inner CV in ext_tuned_lda / the paper):
  Raw (784D), PCA-100, LDA-9 (reg=3.0), PCA-100+LDA-9 (reg=0.3)
Classifier: 1-NN in the projected space (ext_common.knn_accuracy_multi).
"""
import numpy as np
import pandas as pd

import ext_common as ec

MNIST_C = ec.EXTRA / "mnist_c" / "mnist_c"
# canonical MNIST-C corruption list (the 15 published ones, without identity)
CORRUPTIONS = [
    "brightness", "canny_edges", "dotted_line", "fog", "glass_blur",
    "impulse_noise", "motion_blur", "rotate", "scale", "shear",
    "shot_noise", "spatter", "stripe", "translate", "zigzag",
]


def load_mnist_indices(n_train=10000, n_test=2000, seed=0):
    """Exact replica of ec.load_mnist that also returns the selected indices.

    The same rng object is shared between the training draw and the test draw,
    exactly as in the original function, so the subsets are identical.
    """
    Xtr = ec._read_idx(ec.EXTRA / "train-images-idx3-ubyte.gz").reshape(-1, 784)
    ytr = ec._read_idx(ec.EXTRA / "train-labels-idx1-ubyte.gz")
    Xte = ec._read_idx(ec.EXTRA / "t10k-images-idx3-ubyte.gz").reshape(-1, 784)
    yte = ec._read_idx(ec.EXTRA / "t10k-labels-idx1-ubyte.gz")
    rng = np.random.default_rng(seed)

    def balanced_subset(X, y, n):
        idx = []
        per = n // 10
        for c in range(10):
            pool = np.where(y == c)[0]
            idx.append(rng.choice(pool, size=per, replace=False))
        idx = np.concatenate(idx)
        rng.shuffle(idx)
        return X[idx].astype(np.float64) / 255.0, y[idx].astype(np.int64), idx

    Xtr, ytr, itr = balanced_subset(Xtr, ytr, n_train)
    Xte, yte, ite = balanced_subset(Xte, yte, n_test)
    return Xtr, ytr, Xte, yte, itr, ite


def load_corruption(name, idx):
    """Test images of one MNIST-C corruption, restricted to the shared subset."""
    base = MNIST_C / name
    X = np.load(base / "test_images.npy").reshape(-1, 784)[idx].astype(np.float64) / 255.0
    y = np.load(base / "test_labels.npy")[idx].astype(np.int64)
    return X, y


def main():
    # --- shared subsets (seed=0, same rng state as ec.load_mnist) -------------
    Xtr, ytr, Xte, yte, itr, ite = load_mnist_indices(n_train=10000, n_test=2000, seed=0)

    # sanity 1: the replica equals the loader used by every other experiment
    Xtr_ref, ytr_ref, Xte_ref, yte_ref = ec.load_mnist(n_train=10000, n_test=2000, seed=0)
    assert np.array_equal(Xtr, Xtr_ref) and np.array_equal(ytr, ytr_ref)
    assert np.array_equal(Xte, Xte_ref) and np.array_equal(yte, yte_ref)
    print("check 1: subset replica matches ec.load_mnist", flush=True)

    # sanity 2: identity corruption == original MNIST images and labels
    Xid, yid = load_corruption("identity", ite)
    assert np.array_equal(Xid, Xte) and np.array_equal(yid, yte), "identity mismatch"
    print("check 2: MNIST-C identity matches the shared test subset", flush=True)

    # --- projections fitted on the clean training subset ---------------------
    p100 = ec.PCA(100).fit(Xtr)
    lda = ec.LDA(reg=3.0).fit(Xtr, ytr)
    lda2 = ec.LDA(reg=0.3).fit(p100.transform(Xtr), ytr)
    methods = {
        "Raw (784D)": lambda X: X,
        "PCA-100": p100.transform,
        "LDA-9 (reg=3.0)": lda.transform,
        "PCA-100+LDA-9 (reg=0.3)": lambda X: lda2.transform(p100.transform(X)),
    }
    Ztr = {name: proj(Xtr) for name, proj in methods.items()}
    clean = {name: ec.knn_accuracy_multi(Ztr[name], ytr, proj(Xte), yte, ks=(1,))[1]
             for name, proj in methods.items()}
    print("clean 1-NN:", {k: round(v, 4) for k, v in clean.items()}, flush=True)

    # --- evaluate every corruption ------------------------------------------
    rows = []
    for corruption in CORRUPTIONS:
        Xn, yn = load_corruption(corruption, ite)
        assert np.array_equal(yn, yte)
        accs = {}
        for name, proj in methods.items():
            acc = ec.knn_accuracy_multi(Ztr[name], ytr, proj(Xn), yn, ks=(1,))[1]
            accs[name] = acc
            rows.append({"corruption": corruption, "method": name, "acc": acc})
        print(corruption, {k: round(v, 4) for k, v in accs.items()}, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "mnist_c.csv", index=False)
    print((df.pivot(index="corruption", columns="method", values="acc") * 100).round(2).to_string())
    means = df.groupby("method").acc.mean().sort_values(ascending=False)
    print("\nmean over 15 corruptions:\n", (means * 100).round(2).to_string())


if __name__ == "__main__":
    main()
