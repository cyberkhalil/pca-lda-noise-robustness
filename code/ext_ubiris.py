"""PCA vs LDA robustness on UBIRIS.v2 (real visible-light iris images).

UBIRIS.v2 images are 400x300 (or 800x600 per the official readme) colour TIFFs
taken with a Canon EOS 5D at 4-8 m.  Every file is named

    C{ID_EYE}_S{ID_SESSION}_I{ID_IMAGE}.tiff

with odd ID_EYE = right eye and even ID_EYE = left eye; the pair (2k, 2k+1)
belongs to the same person k = (ID_EYE - 1) // 2.  ID_SESSION is 1 or 2 and
ID_IMAGE runs 1..15 (different distances and angles).

Protocol
--------
* Files are discovered recursively under ``data_extra/ubiris2`` so the script
  can be run on a partially extracted archive and re-run later on the whole
  set without modification (``Thumbs.db`` and any non-TIFF file is ignored).
* Each image is read one at a time (grayscale, resized to 64x48 = 3072 dims)
  and stored as float32 in [0, 1].
* Stratified split per subject: ~60% train / 40% test, round-robin over the
  (eye, session) groups so the test images come from sessions/eyes different
  from the training ones whenever possible.  Subjects with fewer than 3
  images are excluded (they cannot have both a training and a test sample);
  the number of excluded subjects/images is printed.
* Conditions: Clean (one run) and Gaussian sigma in {0.2, 0.3} and
  salt-and-pepper 0.2, 10 repeats each, with the *same* noisy realisations
  shared by all methods (paired design).
* Methods: Raw, PCA-100, and LDA with the shrinkage epsilon chosen by 5-fold
  CV on the clean training set (``select_reg`` from ``ext_tuned_lda``, same
  pattern as the ORL experiment there: LDA is fitted in the PCA-100 subspace
  because a raw 3072x3072 LDA is numerically singular and far too slow to
  cross-validate).  Classifier: 1-NN.
"""
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import ext_common as ec
from ext_tuned_lda import select_reg

N_REP = 10
SEED = 7
IMG_SIZE = (64, 48)  # PIL size (width, height) -> 3072 features
LEVELS = [("clean", 0.0), ("gaussian", 0.2), ("gaussian", 0.3), ("saltpepper", 0.2)]
NAME_RE = re.compile(r"C(\d+)_S(\d+)_I(\d+)\.tiff$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def discover(root):
    """Recursively list every UBIRIS TIFF with its parsed (eye, session, image)."""
    records = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        m = NAME_RE.search(path.name)
        if m is None:
            continue
        eye, session, image = (int(g) for g in m.groups())
        records.append({"path": path, "eye": eye, "session": session,
                        "image": image, "subject": (eye - 1) // 2})
    return records


def load_images(records):
    """Read one TIFF at a time -> float32 matrix (n, 3072) in [0, 1].

    Unreadable files (e.g. a TIFF still being extracted) are skipped with a
    warning; returns the matrix and the records that were actually loaded.
    """
    X = np.empty((len(records), IMG_SIZE[0] * IMG_SIZE[1]), dtype=np.float32)
    kept, n = [], 0
    for rec in records:
        try:
            with Image.open(rec["path"]) as im:
                arr = np.asarray(im.convert("L").resize(IMG_SIZE, Image.BILINEAR),
                                 dtype=np.float32) / 255.0
        except Exception as exc:  # truncated / partially written file
            print(f"warning: skipping unreadable {rec['path']}: {exc}", flush=True)
            continue
        X[n] = arr.ravel()
        kept.append(rec)
        n += 1
    return X[:n], kept


def split_subjects(records, test_frac=0.4, seed=0):
    """Stratified per-subject split, spreading test images over eyes/sessions.

    Returns (train_idx, test_idx, excluded_subjects, excluded_images).
    """
    rng = np.random.default_rng(seed)
    by_subject = defaultdict(list)
    for i, rec in enumerate(records):
        by_subject[rec["subject"]].append((i, rec))

    train, test, excl_s, excl_n = [], [], 0, 0
    for subj in sorted(by_subject):
        items = by_subject[subj]
        if len(items) < 3:
            excl_s += 1
            excl_n += len(items)
            continue
        groups = defaultdict(list)
        for i, rec in items:
            groups[(rec["eye"], rec["session"])].append(i)
        keys = sorted(groups)
        rng.shuffle(keys)
        for k in keys:
            rng.shuffle(groups[k])
        # round-robin across (eye, session) groups: the first picks become the
        # test set, so it covers as many different eyes/sessions as possible.
        order = []
        while any(groups[k] for k in keys):
            for k in keys:
                if groups[k]:
                    order.append(groups[k].pop())
        n = len(order)
        n_test = max(1, min(n - 1, int(round(test_frac * n))))
        test.extend(order[:n_test])
        train.extend(order[n_test:])
    return np.array(train), np.array(test), excl_s, excl_n


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
def build_methods(Xtr, ytr):
    pca = ec.PCA(100).fit(Xtr)
    Ztr = pca.transform(Xtr).astype(np.float64)
    reg, means = select_reg(Ztr, ytr, seed=0)
    print(f"  LDA shrinkage selected by 5-fold CV: reg={reg}", flush=True)
    print("  CV 1-NN per reg:", {k: round(v, 4) for k, v in means.items()}, flush=True)
    lda = ec.LDA(reg=reg).fit(Ztr, ytr)
    methods = {
        f"Raw ({Xtr.shape[1]}D)": lambda X: X,
        "PCA-100": pca.transform,
        f"LDA (CV-tuned, reg={reg})": lambda X: lda.transform(
            pca.transform(X).astype(np.float64)),
    }
    return methods, reg


def main():
    t0 = time.time()
    root = ec.EXTRA / "ubiris2"
    records = discover(root)
    print(f"UBIRIS.v2: {len(records)} TIFF files under {root}", flush=True)
    X, records = load_images(records)
    t_load = time.time() - t0
    print(f"loaded {X.shape} in {t_load:.1f}s", flush=True)

    tr, te, excl_s, excl_n = split_subjects(records, seed=0)
    y = np.array([r["subject"] for r in records], dtype=np.int64)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    n_subj = len(np.unique(y))
    print(f"subjects: {n_subj} | images: {len(records)} | "
          f"excluded subjects: {excl_s} ({excl_n} images)", flush=True)
    print(f"train {Xtr.shape}  test {Xte.shape}  "
          f"classes train/test {len(np.unique(ytr))}/{len(np.unique(yte))}", flush=True)

    t1 = time.time()
    methods, reg = build_methods(Xtr, ytr)
    t_fit = time.time() - t1
    print(f"methods fitted in {t_fit:.1f}s: {list(methods)}", flush=True)

    rows = []
    seeds = np.random.default_rng(SEED).integers(0, 2 ** 31 - 1, size=(len(LEVELS), N_REP))
    t1 = time.time()
    for li, (noise, level) in enumerate(LEVELS):
        for rep in range(1 if level == 0 else N_REP):
            rng = np.random.default_rng(int(seeds[li, rep]))
            Xn = Xte.copy() if level == 0 else ec.NOISE[noise](Xte, level, rng)
            for name, proj in methods.items():
                acc = ec.knn_accuracy_multi(proj(Xtr), ytr, proj(Xn), yte, ks=(1,))[1]
                rows.append({"noise": noise, "level": level, "repeat": rep,
                             "method": name, "acc_1nn": acc})
        print(f"  done {noise} {level}", flush=True)
    t_eval = time.time() - t1

    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "ubiris_accuracy.csv", index=False)
    agg = (df.groupby(["noise", "level", "method"]).acc_1nn
             .agg(["mean", "std"]).reset_index())
    agg.to_csv(ec.RESULTS / "ubiris_summary.csv", index=False)
    piv = agg.pivot_table(index=["noise", "level"], columns="method", values="mean")
    print((piv * 100).round(2).to_string())
    print(f"reg={reg} | load {t_load:.1f}s | fit {t_fit:.1f}s | "
          f"eval {t_eval:.1f}s | total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
