"""Real-world digital degradations that are not i.i.d. synthetic noise:
JPEG compression, resolution loss, bit-depth quantisation, motion blur and
gamma (illumination) changes. All are produced by genuine codecs/optics or
standard image pipelines, not by an assumed noise distribution.
"""
import io

import numpy as np
import pandas as pd
from PIL import Image

import ext_common as ec


def to_uint8(img):
    return np.clip(np.round(img * 255), 0, 255).astype(np.uint8)


def jpeg(img, quality):
    arr = to_uint8(img).reshape(8, 8) if img.size == 64 else to_uint8(img).reshape(112, 92)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = np.array(Image.open(buf), dtype=np.float64) / 255.0
    return out.reshape(img.shape)


def resize_loss(img, factor):
    side = int(round(8 / factor)) if img.size == 64 else None
    if img.size == 64:
        small = Image.fromarray(to_uint8(img).reshape(8, 8)).resize((side, side), Image.BILINEAR)
        back = small.resize((8, 8), Image.BILINEAR)
        return np.array(back, dtype=np.float64).ravel() / 255.0
    small = Image.fromarray(to_uint8(img).reshape(112, 92)).resize((92 // factor, 112 // factor), Image.BILINEAR)
    back = small.resize((92, 112), Image.BILINEAR)
    return np.array(back, dtype=np.float64).ravel() / 255.0


def quantize(img, bits):
    levels = 2 ** bits - 1
    return np.round(img * levels) / levels


def motion_blur(img, length):
    k = np.ones(length) / length
    out = img.reshape(8, 8)
    pad = np.pad(out, ((0, 0), (length // 2, length // 2)), mode="edge")
    res = sum(k[i] * pad[:, i:i + 8] for i in range(length))
    return np.clip(res.reshape(img.shape), 0, 1)


def gamma(img, g):
    return np.clip(img ** g, 0, 1)


CONDITIONS = [
    ("JPEG q=20", lambda x: jpeg(x, 20)),
    ("JPEG q=10", lambda x: jpeg(x, 10)),
    ("Half resolution", lambda x: resize_loss(x, 2)),
    ("Third resolution", lambda x: resize_loss(x, 3)),
    ("4-bit", lambda x: quantize(x, 4)),
    ("3-bit", lambda x: quantize(x, 3)),
    ("Motion blur 3", lambda x: motion_blur(x, 3)),
    ("Motion blur 5", lambda x: motion_blur(x, 5)),
    ("Gamma 0.5", lambda x: gamma(x, 0.5)),
    ("Gamma 2.0", lambda x: gamma(x, 2.0)),
]


def evaluate(name, Xtr, ytr, Xte, yte, methods, levels):
    rows = []
    for label, fn in levels:
        Xn = np.stack([fn(x) for x in Xte])
        for m, proj in methods.items():
            acc = ec.knn_accuracy_multi(proj(Xtr), ytr, proj(Xn), yte, ks=(1,))[1]
            rows.append({"dataset": name, "condition": label, "method": m, "acc_1nn": acc})
        print(name, label, flush=True)
    return rows


def main():
    Xtr, ytr, Xte, yte = ec.load_uci()
    p30 = ec.PCA(30).fit(Xtr)
    lda = ec.LDA(reg=1.0).fit(Xtr, ytr)
    methods = {"Raw (64D)": lambda X: X, "PCA-30": p30.transform, "LDA-9": lda.transform}
    rows = evaluate("UCI-8x8", Xtr, ytr, Xte, yte, methods, CONDITIONS)

    X, y = ec.load_orl()
    tr = np.concatenate([np.where(y == s)[0][:5] for s in range(40)])
    te = np.concatenate([np.where(y == s)[0][5:] for s in range(40)])
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    pca = ec.PCA(100).fit(Xtr)
    lda = ec.LDA(reg=1.0).fit(pca.transform(Xtr), ytr)
    methods = {"Raw": lambda Z: Z, "PCA-100": pca.transform,
               "PCA-100+LDA-39": lambda Z: lda.transform(pca.transform(Z))}
    orl_conditions = [("JPEG q=20", lambda x: jpeg(x, 20)), ("JPEG q=10", lambda x: jpeg(x, 10)),
                      ("Half resolution", lambda x: resize_loss(x, 2)), ("Gamma 0.5", lambda x: gamma(x, 0.5)),
                      ("Gamma 2.0", lambda x: gamma(x, 2.0))]
    rows += evaluate("ORL-faces", Xtr, ytr, Xte, yte, methods, orl_conditions)

    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "real_degradations.csv", index=False)
    print(df.pivot_table(index=["dataset", "condition"], columns="method", values="acc_1nn").round(4).to_string())


if __name__ == "__main__":
    main()
