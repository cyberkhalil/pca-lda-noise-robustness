"""PCA vs LDA on the Yale Face Database (15 subjects x 11 images, real faces
with strong illumination changes - the biometric counterpart of the ORL set).

Data: the original 165 grayscale GIF images (320x243) distributed by Yale,
downloaded from the public Wayback copy of
http://vision.ucsd.edu/datasets/yale_face_dataset_original/yalefaces.zip
(the FTP link on Yale's page is dead; the UCSD mirror has been removed).
In the original archive ``subject01.centerlight`` is distributed as
``subject01.gif`` and ``subject01.glasses.gif`` duplicates ``subject01.glasses``;
the local copy ``data_extra/yalefaces/subjectNN/subjectNN.<variant>`` therefore
has exactly 11 images per subject (variant in centerlight, glasses, happy,
leftlight, noglasses, normal, rightlight, sad, sleepy, surprised, wink).

Protocol: images are converted to grayscale, resized to 64x64 (Lanczos) and
normalised to [0, 1]; stratified 5-fold CV (seed=0, 8-9 training and 2-3 test
images per subject in every fold).  Methods: Raw (4096D), PCA-95%, PCA-30,
LDA-14 and PCA-30+LDA-14, both with the shrinkage selected by ``select_reg``
(5-fold inner CV on the clean training set, seed=0).  Because the raw
dimensionality is 4096, LDA is trained after the PCA-30 reduction, exactly as
the ORL experiment trains LDA after PCA-100; the two LDA entries are therefore
the same projection and are reported under both protocol labels.
Noise: Gaussian 0.1/0.2/0.3 and salt-and-pepper 0.1/0.2, 10 repeats with paired
realisations shared by all methods, 1-NN classifier.
"""
import numpy as np
import pandas as pd
from PIL import Image

import ext_common as ec
from ext_tuned_lda import select_reg, stratified_folds

N_REP = 10
LEVELS = [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2), ("gaussian", 0.3),
          ("saltpepper", 0.1), ("saltpepper", 0.2)]
SEED = 0
SIZE = 64
N_FOLDS = 5


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_yale():
    """165 Yale faces as 64x64 grayscale vectors in [0, 1]."""
    base = ec.EXTRA / "yalefaces"
    X, y = [], []
    for s in range(1, 16):
        sub = f"subject{s:02d}"
        files = sorted(p for p in (base / sub).iterdir() if p.is_file())
        if len(files) != 11:
            raise RuntimeError(f"{sub}: expected 11 images, found {len(files)}")
        for f in files:
            im = Image.open(f).convert("L").resize((SIZE, SIZE), Image.LANCZOS)
            X.append(np.asarray(im, dtype=np.float64).ravel() / 255.0)
            y.append(s - 1)
    return np.stack(X), np.array(y, dtype=np.int64)


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
def build_methods(Xtr, ytr):
    methods = {f"Raw ({Xtr.shape[1]}D)": lambda X: X}
    p95 = ec.PCA(0.95).fit(Xtr)
    p30 = ec.PCA(30).fit(Xtr)
    # dimension is chosen on each training fold, so keep one method name
    methods["PCA-95%"] = p95.transform
    methods["PCA-30"] = p30.transform

    Ztr = p30.transform(Xtr)
    reg, means = select_reg(Ztr, ytr, seed=SEED)
    print(f"  select_reg on PCA-30 -> reg={reg}", flush=True)
    print("  inner-CV 1-NN:", {k: round(v, 4) for k, v in means.items()}, flush=True)
    lda = ec.LDA(reg=reg, n_components=14).fit(Ztr, ytr)
    methods["LDA-14 (CV-tuned)"] = lambda X: lda.transform(p30.transform(X))
    # same projection: LDA is trained after PCA-30 for this 4096D dataset
    methods["PCA-30+LDA-14 (CV-tuned)"] = methods["LDA-14 (CV-tuned)"]
    return methods, p95.n_components_


def main():
    X, y = load_yale()
    print(f"Yale faces: {X.shape}, classes {np.unique(y).size}, "
          f"{np.bincount(y).tolist()} images per subject", flush=True)
    folds = stratified_folds(y, n_folds=N_FOLDS, seed=SEED)
    print(f"stratified {N_FOLDS}-fold CV (seed={SEED}); test sizes "
          f"{[int(np.sum(folds == f)) for f in range(N_FOLDS)]}", flush=True)

    rows = []
    for f in range(N_FOLDS):
        tr, te = folds != f, folds == f
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        methods, n95 = build_methods(Xtr, ytr)
        print(f"fold {f}: train {Xtr.shape} test {Xte.shape} PCA-95%={n95} "
              f"methods={list(methods)}", flush=True)
        seeds = np.random.default_rng(100 + f).integers(
            0, 2 ** 31 - 1, size=(len(LEVELS), N_REP))
        for li, (noise, level) in enumerate(LEVELS):
            for rep in range(1 if level == 0 else N_REP):
                rng = np.random.default_rng(int(seeds[li, rep]))
                Xn = Xte if level == 0 else ec.NOISE[noise](Xte, level, rng)
                for name, proj in methods.items():
                    acc = ec.knn_accuracy_multi(
                        proj(Xtr), ytr, proj(Xn), yte, ks=(1,))[1]
                    rows.append({"fold": f, "noise": noise, "level": level,
                                 "repeat": rep, "method": name, "acc_1nn": acc})
        print(f"fold {f} done", flush=True)

    df = pd.DataFrame(rows)
    per_fold = df.groupby(["fold", "noise", "level", "method"]).acc_1nn.mean().reset_index()
    agg = per_fold.groupby(["noise", "level", "method"]).acc_1nn.agg(
        ["mean", "std"]).reset_index()
    agg.to_csv(ec.RESULTS / "yale_summary.csv", index=False)
    print("saved", ec.RESULTS / "yale_summary.csv", flush=True)
    print("mean accuracy (%) per noise/level:", flush=True)
    print((agg.pivot_table(index=["noise", "level"], columns="method",
                           values="mean") * 100).round(2).to_string(), flush=True)
    print("std across folds (%):", flush=True)
    print((agg.pivot_table(index=["noise", "level"], columns="method",
                           values="std") * 100).round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
