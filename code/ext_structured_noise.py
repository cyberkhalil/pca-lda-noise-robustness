"""Structured corruptions beyond i.i.d. noise: blur, occlusion and low-light
Poisson noise, plus confusion matrices of the projected classifiers."""
import numpy as np
import pandas as pd

import ext_common as ec

N_REP = 10


def gaussian_blur(X, sigma, rng=None):
    if sigma <= 0:
        return X.copy()
    radius = max(1, int(np.ceil(3 * sigma)))
    xs = np.arange(-radius, radius + 1)
    k = np.exp(-(xs ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    out = X.reshape(-1, 8, 8)
    # separable convolution with edge padding
    pad = np.pad(out, ((0, 0), (0, 0), (radius, radius)), mode="edge")
    tmp = sum(k[i] * pad[:, :, i:i + 8] for i in range(len(k)))
    pad = np.pad(tmp, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    tmp = sum(k[i] * pad[:, i:i + 8, :] for i in range(len(k)))
    return np.clip(tmp.reshape(X.shape), 0, 1)


def occlusion(X, size, rng):
    Y = X.reshape(-1, 8, 8).copy()
    for i in range(Y.shape[0]):
        r = rng.integers(0, 8 - size + 1)
        c = rng.integers(0, 8 - size + 1)
        Y[i, r:r + size, c:c + size] = 0.0
    return Y.reshape(X.shape)


def poisson_noise(X, scale, rng):
    return np.clip(rng.poisson(X * scale) / scale, 0, 1)


CONDITIONS = {
    "blur": (gaussian_blur, [0.5, 1.0, 1.5]),
    "occlusion": (occlusion, [2, 3, 4]),
    "poisson": (poisson_noise, [30, 15, 8]),
}


def main():
    Xtr, ytr, Xte, yte = ec.load_uci()
    p30 = ec.PCA(30).fit(Xtr)
    lda = ec.LDA().fit(Xtr, ytr)
    lda2 = ec.LDA().fit(p30.transform(Xtr), ytr)
    methods = {
        "Raw (64D)": lambda X: X,
        "PCA-30": p30.transform,
        "LDA-9": lda.transform,
        "PCA-30+LDA-9": lambda X: lda2.transform(p30.transform(X)),
    }
    rows = []
    seeds = np.random.default_rng(77).integers(0, 2 ** 31 - 1, size=(len(CONDITIONS), 5, N_REP))
    for ci, (name, (fn, levels)) in enumerate(CONDITIONS.items()):
        for li, level in enumerate(levels):
            for rep in range(N_REP):
                rng = np.random.default_rng(int(seeds[ci, li, rep]))
                Xn = fn(Xte, level, rng) if name != "blur" else fn(Xte, level)
                for m, proj in methods.items():
                    acc = ec.knn_accuracy_multi(proj(Xtr), ytr, proj(Xn), yte, ks=(1,))[1]
                    rows.append({"corruption": name, "level": level, "repeat": rep,
                                 "method": m, "acc_1nn": acc})
            print(name, level, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "structured_corruption.csv", index=False)
    agg = df.groupby(["corruption", "level", "method"]).acc_1nn.agg(["mean", "std"]).reset_index()
    agg.to_csv(ec.RESULTS / "structured_corruption_summary.csv", index=False)
    print((agg.pivot_table(index=["corruption", "level"], columns="method", values="mean") * 100).round(2).to_string())

    # ---- confusion matrices at Gaussian sigma=0.3 (averaged over ten realisations)
    p30 = ec.PCA(30).fit(Xtr)
    lda = ec.LDA().fit(Xtr, ytr)
    for name, proj in [("PCA-30", p30.transform), ("LDA-9", lda.transform)]:
        Ztr = proj(Xtr)
        conf = np.zeros((10, 10))
        for rep in range(N_REP):
            rng = np.random.default_rng(300 + rep)
            Xn = ec.gaussian_noise(Xte, 0.3, rng)
            Zte = proj(Xn)
            d2 = ((Zte ** 2).sum(1)[:, None] - 2 * Zte @ Ztr.T + (Ztr ** 2).sum(1)[None, :])
            pred = ytr[d2.argmin(1)]
            for t, p in zip(yte, pred):
                conf[t, p] += 1
        conf /= conf.sum(axis=1, keepdims=True)
        pd.DataFrame(conf * 100, index=range(10), columns=range(10)).to_csv(
            ec.RESULTS / f"confusion_{name.replace('-', '_')}_g03.csv")


if __name__ == "__main__":
    main()
