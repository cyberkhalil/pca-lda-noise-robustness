"""Noisy-validation vs clean-validation selection of the LDA shrinkage eps.

Question (paper claim "Noise-Aware Shrinkage"): the shrinkage parameter of the
regularised LDA is currently chosen by 5-fold CV on *clean* training data. What
happens if eps is instead chosen on validation folds corrupted with Gaussian
noise at the same level sigma as the test set?

Protocol (exactly as specified):
  * UCI: PCA-30 fitted once on the clean training set, then LDA-9.
  * ORL: first 5 images/class train, last 5 test, PCA-100, then LDA-39.
  * For each sigma in {0.1, 0.2, 0.3} (Gaussian noise, ec.NOISE["gaussian"],
    i.e. noise added in raw feature space and clipped to [0, 1]):
      1. eps_clean  : 5-fold stratified CV on the clean training set
                      (same folds as ext_tuned_lda.select_reg(seed=0)).
      2. eps_noisy  : the same 5 folds, but the *validation* fold only is
                      corrupted with noise of level sigma; the training fold
                      stays clean. N_VAL_REPS = 10 independent noise draws per
                      fold, averaged over folds and draws.
      3. eps_oracle : best eps on the noisy test set (reference / upper bound
                      only; it peeks at the test data).
      4. acc_clean / acc_noisy / acc_oracle: 1-NN accuracy on the noisy test
         set, averaged over N_TEST_REPS = 10 noise realisations that are shared
         (paired) by the three eps choices.

Notes:
  * LDA is always trained on clean data; only the validation folds used to
    *choose* eps are corrupted.
  * REG_GRID is the one of ext_tuned_lda. Ties in argmax go to the smallest
    eps (numpy argmax on the ascending grid).
  * Seeds: folds from stratified_folds(y, 5, seed=0) (identical to
    ext_tuned_lda); validation/test noise seeds are drawn from a master RNG
    seeded with SEED_BASE[dataset] + 10*round(10*sigma).
"""
import time

import numpy as np
import pandas as pd

import ext_common as ec

# same eps grid as ext_tuned_lda.REG_GRID (reg parameter of ext_common.LDA)
REG_GRID = [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
SIGMAS = [0.1, 0.2, 0.3]
N_FOLDS = 5
N_VAL_REPS = 10
N_TEST_REPS = 10
FOLD_SEED = 0  # same seed as ext_tuned_lda.select_reg
SEED_BASE = {"UCI-8x8": 4242, "ORL-faces": 5151}


def stratified_folds(y, n_folds=N_FOLDS, seed=FOLD_SEED):
    """Identical to ext_tuned_lda.stratified_folds."""
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds


def one_nn(Ptr, ytr, Pte, yte):
    return ec.knn_accuracy_multi(Ptr, ytr, Pte, yte, ks=(1,))[1]


def run_dataset(name, Xtr, ytr, Xte, yte, pca_dim):
    t0 = time.time()
    pca = ec.PCA(pca_dim).fit(Xtr)          # clean, unsupervised, fit once
    Ztr = pca.transform(Xtr)
    folds = stratified_folds(ytr)
    rows = []
    for sigma in SIGMAS:
        rng_master = np.random.default_rng(SEED_BASE[name] + int(round(10 * sigma)))
        val_seeds = rng_master.integers(0, 2 ** 31 - 1, size=(N_FOLDS, N_VAL_REPS))
        test_seeds = rng_master.integers(0, 2 ** 31 - 1, size=N_TEST_REPS)

        # ---- 1./2. eps_clean and eps_noisy from 5-fold CV -------------------
        curve_clean = np.zeros(len(REG_GRID))
        curve_noisy = np.zeros(len(REG_GRID))
        for f in range(N_FOLDS):
            tr = np.where(folds != f)[0]
            va = np.where(folds == f)[0]
            Zva = Ztr[va]
            # noisy validation views, one per draw (raw noise -> PCA)
            Zva_noisy = np.vstack([
                pca.transform(ec.gaussian_noise(Xtr[va], sigma,
                                               np.random.default_rng(int(val_seeds[f, r]))))
                for r in range(N_VAL_REPS)])
            yva_tiled = np.tile(ytr[va], N_VAL_REPS)
            for gi, reg in enumerate(REG_GRID):
                lda = ec.LDA(reg=reg).fit(Ztr[tr], ytr[tr])   # clean training
                Ptr = lda.transform(Ztr[tr])
                curve_clean[gi] += one_nn(Ptr, ytr[tr], lda.transform(Zva), ytr[va])
                curve_noisy[gi] += one_nn(Ptr, ytr[tr], lda.transform(Zva_noisy), yva_tiled)
        curve_clean /= N_FOLDS
        # each knn call above already averages over the N_VAL_REPS draws
        curve_noisy /= N_FOLDS
        eps_clean = REG_GRID[int(np.argmax(curve_clean))]
        eps_noisy = REG_GRID[int(np.argmax(curve_noisy))]

        # ---- 3./4. test accuracy on shared noisy realisations ---------------
        Zte_noisy = np.vstack([
            pca.transform(ec.gaussian_noise(Xte, sigma, np.random.default_rng(int(s))))
            for s in test_seeds])
        yte_tiled = np.tile(yte, N_TEST_REPS)
        acc_test = np.zeros(len(REG_GRID))
        for gi, reg in enumerate(REG_GRID):
            lda = ec.LDA(reg=reg).fit(Ztr, ytr)               # clean training
            acc_test[gi] = one_nn(lda.transform(Ztr), ytr,
                                  lda.transform(Zte_noisy), yte_tiled)
        eps_oracle = REG_GRID[int(np.argmax(acc_test))]

        def at(eps):
            return float(acc_test[REG_GRID.index(eps)])

        rows.append({
            "dataset": name, "sigma": sigma,
            "eps_clean": eps_clean, "eps_noisy": eps_noisy, "eps_oracle": eps_oracle,
            "acc_clean": at(eps_clean), "acc_noisy": at(eps_noisy),
            "acc_oracle": at(eps_oracle),
        })
        print(f"[{name}] sigma={sigma}: eps_clean={eps_clean} "
              f"eps_noisy={eps_noisy} eps_oracle={eps_oracle} "
              f"acc_clean={at(eps_clean):.4f} acc_noisy={at(eps_noisy):.4f} "
              f"acc_oracle={at(eps_oracle):.4f}", flush=True)
        print("  clean val curve:", np.round(curve_clean, 4), flush=True)
        print("  noisy val curve:", np.round(curve_noisy, 4), flush=True)
        print("  test  curve:    ", np.round(acc_test, 4), flush=True)
    print(f"[{name}] done in {time.time() - t0:.1f}s", flush=True)
    return rows


def main():
    rows = []

    Xtr, ytr, Xte, yte = ec.load_uci()
    rows += run_dataset("UCI-8x8", Xtr, ytr, Xte, yte, pca_dim=30)

    Xf, yf = ec.load_orl()
    tr = np.concatenate([np.where(yf == s)[0][:5] for s in range(40)])
    te = np.concatenate([np.where(yf == s)[0][5:] for s in range(40)])
    rows += run_dataset("ORL-faces", Xf[tr], yf[tr], Xf[te], yf[te], pca_dim=100)

    df = pd.DataFrame(rows, columns=["dataset", "sigma", "eps_clean", "eps_noisy",
                                    "eps_oracle", "acc_clean", "acc_noisy",
                                    "acc_oracle"])
    out = ec.RESULTS / "noisy_eps.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print("written:", out)


if __name__ == "__main__":
    main()
