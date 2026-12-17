"""Realistic camera-sensor noise: Poisson-Gaussian (Foi et al., 2008) model.

The noise variance follows  var = a * x + b : photon shot noise (Poisson,
a = 1/full_well) plus read noise (Gaussian, b = read_sigma^2).  The sensor
output is clipped to [0, 1], gamma encoded (sRGB approximation, 1/2.2) and
optionally JPEG compressed.  Evaluated on the UCI 8x8 digits with the same
projections and 1-NN protocol as the other extended experiments.
"""
import io

import numpy as np
import pandas as pd
from PIL import Image

import ext_common as ec

N_REP = 10
GAMMA_SRGB = 1 / 2.2

# ISO-like sensor settings: (label, full well [e-], read-noise sigma)
SENSOR_CONFIGS = [
    ("FW4000_read0.005", 4000, 0.005),
    ("FW1000_read0.01", 1000, 0.01),
    ("FW250_read0.02", 250, 0.02),
]
JPEG_QUALITY = 90
JPEG_CONFIG = "FW1000_read0.01"  # middle ISO setting, also evaluated with JPEG


def to_uint8(X):
    return np.clip(np.round(X * 255), 0, 255).astype(np.uint8)


def jpeg_compress(X, quality):
    """JPEG round-trip of every 8x8 image (PIL), returning floats in [0, 1]."""
    out = np.empty_like(X)
    for i, x in enumerate(X):
        buf = io.BytesIO()
        Image.fromarray(to_uint8(x).reshape(8, 8)).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf), dtype=np.float64).ravel() / 255.0
    return out


def sensor_noise(X, full_well, read_sigma, gamma_enc, rng, jpeg_quality=None):
    """Poisson-Gaussian sensor noise + gamma encoding (+ optional JPEG).

    X is treated as linear radiance in [0, 1].  full_well is the number of
    electrons at saturation, read_sigma the read-noise standard deviation.
    """
    photons = np.clip(X, 0, 1) * full_well
    shot = rng.poisson(photons) / full_well
    y = shot + rng.normal(0, read_sigma, size=X.shape)
    y = np.clip(y, 0, 1) ** gamma_enc
    if jpeg_quality is not None:
        y = jpeg_compress(y, jpeg_quality)
    return np.clip(y, 0, 1)


def main():
    Xtr, ytr, Xte, yte = ec.load_uci()
    p30 = ec.PCA(30).fit(Xtr)
    lda = ec.LDA(reg=1.0).fit(Xtr, ytr)
    lda2 = ec.LDA(reg=1.0).fit(p30.transform(Xtr), ytr)
    methods = {
        "Raw (64D)": lambda X: X,
        "PCA-30": p30.transform,
        "LDA-9": lda.transform,
        "PCA-30+LDA-9": lambda X: lda2.transform(p30.transform(X)),
    }

    # one independent noise realisation per repeat; JPEG reuses the middle
    # ISO seeds so its effect is measured on the very same noisy images
    seeds = np.random.default_rng(2026).integers(0, 2 ** 31 - 1, size=(len(SENSOR_CONFIGS), N_REP))
    mid = [i for i, (n, _, _) in enumerate(SENSOR_CONFIGS) if n == JPEG_CONFIG][0]
    configs = [(name, fw, rs, None, ci) for ci, (name, fw, rs) in enumerate(SENSOR_CONFIGS)]
    configs.append((f"{JPEG_CONFIG}_jpeg{JPEG_QUALITY}", *SENSOR_CONFIGS[mid][1:],
                    JPEG_QUALITY, mid))

    rows, runs = [], []
    for cfg_name, fw, rs, q, seed_row in configs:
        noisy = []
        for rep in range(N_REP):
            rng = np.random.default_rng(int(seeds[seed_row, rep]))
            Xn = sensor_noise(Xte, fw, rs, GAMMA_SRGB, rng, jpeg_quality=q)
            noisy.append(Xn)
            for m, proj in methods.items():
                acc = ec.knn_accuracy_multi(proj(Xtr), ytr, proj(Xn), yte, ks=(1,))[1]
                rows.append({"dataset": "UCI-8x8", "config": cfg_name, "jpeg_quality": q,
                             "method": m, "acc_1nn": acc})
            print(f"{cfg_name} rep {rep:2d}  eff_sigma={np.std(Xn - Xte):.4f}  "
                  f"eff_var={np.std(Xn - Xte) ** 2:.5f}", flush=True)
        noisy = np.stack(noisy)
        ensemble_mean = noisy.mean(axis=0)
        for rep, Xn in enumerate(noisy):
            runs.append({
                "config": cfg_name, "repeat": rep,
                # effective sigma as specified: deviation of the noisy image
                # from the clean linear-radiance image (includes the gamma
                # tone curve, a deterministic shift, not only random noise)
                "eff_sigma": float(np.std(Xn - Xte)),
                # diagnostics: same deviation measured against the gamma-
                # encoded clean image, and the purely stochastic component
                # (per-pixel ensemble mean over the repeats removed)
                "eff_sigma_encoded_clean": float(np.std(Xn - Xte ** GAMMA_SRGB)),
                "eff_sigma_stochastic": float(np.std(Xn - ensemble_mean)),
            })

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(ec.RESULTS / "sensor_noise_runs.csv", index=False)

    df = pd.DataFrame(rows)
    agg = (df.groupby(["dataset", "config", "jpeg_quality", "method"], dropna=False)
           .acc_1nn.agg(acc_mean="mean", acc_std="std").reset_index())
    eff = runs_df.groupby("config").eff_sigma.mean().rename("eff_sigma").reset_index()
    agg = agg.merge(eff, on="config")
    agg["jpeg_quality"] = agg.jpeg_quality.astype("Int64")
    cfg_order = [c[0] for c in configs]
    agg["config"] = pd.Categorical(agg.config, categories=cfg_order, ordered=True)
    agg["method"] = pd.Categorical(agg.method, categories=list(methods), ordered=True)
    agg = agg.sort_values(["config", "method"]).reset_index(drop=True)
    agg = agg[["dataset", "config", "eff_sigma", "jpeg_quality", "method", "acc_mean", "acc_std"]]
    agg.to_csv(ec.RESULTS / "sensor_noise.csv", index=False)

    print()
    print("effective sigma per configuration (mean over repeats):")
    print(eff.set_index("config").round(4).to_string())
    print()
    print("diagnostics per configuration (mean over repeats):")
    print(runs_df.groupby("config")[["eff_sigma", "eff_sigma_encoded_clean",
                                    "eff_sigma_stochastic"]].mean().round(4).to_string())
    print()
    print("1-NN accuracy (%) by configuration and method:")
    print((agg.pivot_table(index="config", columns="method", values="acc_mean", observed=True) * 100)
          .round(2).to_string())


if __name__ == "__main__":
    main()
