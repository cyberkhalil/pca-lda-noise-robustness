"""Revisions requested by the internal review.

1. NCM and whitened-LDA 1-NN on exactly the same noise realisations as the main
   experiment (so that every table agrees).
2. Noise-aware training with a fixed clean 1-NN reference set and 10 test
   repetitions.
3. Class-wise LDA accuracy averaged over ten realisations.
4. Empirical corruption energy (MSE) per noise model and level.
"""
import numpy as np
import pandas as pd

import ext_common as ec
import experiment as base

N_REP = base.N_REPEATS


def ncm_predict(Ztr, ytr, Zte):
    classes = np.unique(ytr)
    means = np.stack([Ztr[ytr == c].mean(axis=0) for c in classes])
    d2 = ((Zte[:, None, :] - means[None, :, :]) ** 2).sum(-1)
    return classes[d2.argmin(1)]


def main_seeds():
    rng_master = np.random.default_rng(42)
    seeds = {}
    for noise_name, (noise_fn, levels) in base.NOISE_MODELS.items():
        seeds[noise_name] = rng_master.integers(0, 2 ** 31 - 1, size=(len(levels), N_REP))
    return seeds


def revision_classifiers():
    Xtr, ytr, Xte, yte = ec.load_uci()
    pca30 = ec.PCA(30).fit(Xtr)
    lda = ec.LDA().fit(Xtr, ytr)
    lda2 = ec.LDA().fit(pca30.transform(Xtr), ytr)
    methods = {
        "Raw (64D)": lambda X: X,
        "PCA-30": pca30.transform,
        "LDA-9": lda.transform,
        "PCA-30+LDA-9": lambda X: lda2.transform(pca30.transform(X)),
    }
    # whitening matrix for the LDA space: (W Sw W^T)^(-1/2)
    W = lda.components_
    Swp = W @ lda.Sw_ @ W.T
    evals, evecs = np.linalg.eigh(Swp)
    whitener = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-12))) @ evecs.T

    rows = []
    seeds = main_seeds()
    for noise_name, (noise_fn, levels) in base.NOISE_MODELS.items():
        for li, level in enumerate(levels):
            for rep in range(N_REP if level > 0 else 1):
                rng = np.random.default_rng(int(seeds[noise_name][li, rep]))
                Xn = noise_fn(Xte, level, rng) if level > 0 else Xte.copy()
                for name, proj in methods.items():
                    Ztr, Zte = proj(Xtr), proj(Xn)
                    acc = ec.knn_accuracy_multi(Ztr, ytr, Zte, yte, ks=(1,))[1]
                    ncm = float((ncm_predict(Ztr, ytr, Zte) == yte).mean())
                    row = {"noise": noise_name, "level": level, "repeat": rep,
                           "method": name, "acc_1nn": acc, "acc_ncm": ncm}
                    if name in ("LDA-9", "PCA-30+LDA-9"):
                        Zw_tr, Zw_te = Ztr @ whitener, Zte @ whitener
                        row["acc_whitened_1nn"] = ec.knn_accuracy_multi(Zw_tr, ytr, Zw_te, yte, ks=(1,))[1]
                    rows.append(row)
            print("classifier revision", noise_name, level, flush=True)
    pd.DataFrame(rows).to_csv(ec.RESULTS / "classifier_revision.csv", index=False)


def revision_augmentation():
    Xtr, ytr, Xte, yte = ec.load_uci()
    rows = []
    for sigma_train in [0.0, 0.1, 0.2, 0.3]:
        rng = np.random.default_rng(42 + int(sigma_train * 100))
        if sigma_train > 0:
            Xa = np.vstack([Xtr] + [ec.gaussian_noise(Xtr, sigma_train, rng) for _ in range(3)])
            ya = np.tile(ytr, 4)
        else:
            Xa, ya = Xtr, ytr
        pca = ec.PCA(30).fit(Xa)
        lda = ec.LDA().fit(Xa, ya)
        # fixed clean reference set
        ref_p, ref_l = pca.transform(Xtr), lda.transform(Xtr)
        for sigma_test in [0.0, 0.1, 0.2, 0.3]:
            accs_p, accs_l = [], []
            for rep in range(N_REP):
                rng_t = np.random.default_rng(1000 + rep)
                Xn = ec.gaussian_noise(Xte, sigma_test, rng_t) if sigma_test > 0 else Xte
                accs_p.append(ec.knn_accuracy_multi(ref_p, ytr, pca.transform(Xn), yte, ks=(1,))[1])
                accs_l.append(ec.knn_accuracy_multi(ref_l, ytr, lda.transform(Xn), yte, ks=(1,))[1])
            rows.append({"sigma_train": sigma_train, "sigma_test": sigma_test,
                         "pca30_mean": float(np.mean(accs_p)), "pca30_std": float(np.std(accs_p)),
                         "lda9_mean": float(np.mean(accs_l)), "lda9_std": float(np.std(accs_l))})
        print("augmentation revision", sigma_train, flush=True)
    pd.DataFrame(rows).to_csv(ec.RESULTS / "augmentation_fixed.csv", index=False)


def revision_classwise():
    Xtr, ytr, Xte, yte = ec.load_uci()
    lda = ec.LDA().fit(Xtr, ytr)
    Ztr = lda.transform(Xtr)
    rows = []
    for sigma in [0.0, 0.1, 0.2, 0.3]:
        accs = []
        for rep in range(1 if sigma == 0 else N_REP):
            rng = np.random.default_rng(5000 + rep)
            Xn = ec.gaussian_noise(Xte, sigma, rng) if sigma > 0 else Xte
            Zte = lda.transform(Xn)
            d2 = ((Zte ** 2).sum(1)[:, None] - 2 * Zte @ Ztr.T + (Ztr ** 2).sum(1)[None, :])
            pred = ytr[d2.argmin(1)]
            accs.append([float((pred[yte == c] == yte[yte == c]).mean()) for c in range(10)])
        accs = np.array(accs)
        for c in range(10):
            rows.append({"sigma": sigma, "digit": c, "mean": accs[:, c].mean(), "std": accs[:, c].std()})
    pd.DataFrame(rows).to_csv(ec.RESULTS / "classwise_lda_mean.csv", index=False)
    print("classwise revision done", flush=True)


def revision_energy():
    _, _, Xte, _ = ec.load_uci()
    rows = []
    for noise, (fn, levels) in base.NOISE_MODELS.items():
        for level in levels:
            if level == 0:
                rows.append({"noise": noise, "level": level, "mse": 0.0})
                continue
            mses = []
            for rep in range(5):
                rng = np.random.default_rng(9000 + rep)
                Xn = fn(Xte, level, rng)
                mses.append(float(((Xn - Xte) ** 2).mean()))
            rows.append({"noise": noise, "level": level, "mse": float(np.mean(mses))})
    pd.DataFrame(rows).to_csv(ec.RESULTS / "corruption_energy.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    revision_energy()
    revision_classwise()
    revision_augmentation()
    revision_classifiers()
