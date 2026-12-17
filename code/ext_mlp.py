"""A one-hidden-layer neural baseline (NumPy MLP), trained clean or with noise."""
import numpy as np
import pandas as pd

import ext_common as ec


class MLP:
    def __init__(self, hidden=256, epochs=40, lr=1e-3, batch=64, seed=0, patience=8):
        self.hidden, self.epochs, self.lr, self.batch = hidden, epochs, lr, batch
        self.seed, self.patience = seed, patience

    def _init(self, d, c):
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0, np.sqrt(2 / d), (d, self.hidden))
        self.b1 = np.zeros(self.hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / self.hidden), (self.hidden, c))
        self.b2 = np.zeros(c)

    def _forward(self, X):
        h = X @ self.W1 + self.b1
        h = np.maximum(h, 0)
        logits = h @ self.W2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        return h, p

    def fit(self, X, y):
        n, d = X.shape
        c = y.max() + 1
        self._init(d, c)
        Y = np.eye(c)[y]
        rng = np.random.default_rng(self.seed + 1)
        idx = rng.permutation(n)
        nval = max(1, int(0.1 * n))
        val, tr = idx[:nval], idx[nval:]
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        best = (1e9, None)
        bad = 0
        for epoch in range(self.epochs):
            perm = rng.permutation(tr)
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                Xb, Yb = X[b], Y[b]
                h, p = self._forward(Xb)
                g = (p - Yb) / len(b)
                gW2 = h.T @ g
                gb2 = g.sum(0)
                gh = (g @ self.W2.T) * (h > 0)
                gW1 = Xb.T @ gh
                gb1 = gh.sum(0)
                grads = [gW1, gb1, gW2, gb2]
                step += 1
                for j, (prm, gr) in enumerate(zip(params, grads)):
                    m[j] = b1 * m[j] + (1 - b1) * gr
                    v[j] = b2 * v[j] + (1 - b2) * gr ** 2
                    mh = m[j] / (1 - b1 ** step)
                    vh = v[j] / (1 - b2 ** step)
                    prm -= self.lr * mh / (np.sqrt(vh) + eps)
            _, pv = self._forward(X[val])
            loss = -np.log(pv[np.arange(nval), y[val]] + 1e-12).mean()
            if loss < best[0] - 1e-5:
                best = (loss, [p.copy() for p in params])
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.W1, self.b1, self.W2, self.b2 = best[1]
        return self

    def predict(self, X):
        return self._forward(X)[1].argmax(1)


def augment(X, y, sigma, copies, rng):
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xs.append(np.clip(X + rng.normal(0, sigma, X.shape), 0, 1))
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def evaluate(model, Xte, yte, noise, level, rng, n_rep=5):
    accs = []
    for _ in range(1 if level == 0 else n_rep):
        Xn = Xte if level == 0 else ec.NOISE[noise](Xte, level, rng)
        accs.append(float((model.predict(Xn) == yte).mean()))
    return float(np.mean(accs))


def main():
    rows = []
    Xtr, ytr, Xte, yte = ec.load_uci()
    settings = [("clean", 0.0, 0.0), ("gaussian", 0.1, 0.0), ("gaussian", 0.2, 0.0),
                ("gaussian", 0.3, 0.0), ("gaussian", 0.3, 0.2), ("saltpepper", 0.2, 0.0)]
    for seed in range(3):
        for noise, level, aug in settings:
            rng = np.random.default_rng(seed)
            Xa, ya = augment(Xtr, ytr, aug, 3, rng) if aug > 0 else (Xtr, ytr)
            model = MLP(seed=seed).fit(Xa, ya)
            acc = evaluate(model, Xte, yte, noise, level, np.random.default_rng(1000 + seed))
            rows.append({"dataset": "UCI-8x8", "seed": seed, "noise": noise, "level": level,
                         "train_noise": aug, "acc_1nn": acc})
            print("UCI", seed, noise, level, "train_noise", aug, round(acc, 4), flush=True)

    Xtr, ytr, Xte, yte = ec.load_mnist(n_train=10000, n_test=2000)
    for seed in range(2):
        model = MLP(hidden=256, epochs=20, seed=seed).fit(Xtr, ytr)
        for noise, level in [("clean", 0.0), ("gaussian", 0.2), ("gaussian", 0.3), ("gaussian", 0.5)]:
            acc = evaluate(model, Xte, yte, noise, level, np.random.default_rng(2000 + seed))
            rows.append({"dataset": "MNIST-28x28", "seed": seed, "noise": noise, "level": level,
                         "train_noise": 0.0, "acc_1nn": acc})
            print("MNIST", seed, noise, level, round(acc, 4), flush=True)

    X, y = ec.load_orl()
    tr = np.concatenate([np.where(y == s)[0][:5] for s in range(40)])
    te = np.concatenate([np.where(y == s)[0][5:] for s in range(40)])
    pca = ec.PCA(100).fit(X[tr])
    Ztr, Zte = pca.transform(X[tr]), pca.transform(X[te])
    for seed in range(3):
        model = MLP(hidden=128, epochs=60, seed=seed).fit(Ztr, y[tr])
        for noise, level in [("clean", 0.0), ("gaussian", 0.1), ("gaussian", 0.2)]:
            accs = []
            for _ in range(5 if level else 1):
                Xn = X[te] if level == 0 else ec.NOISE[noise](X[te], level, np.random.default_rng(seed))
                accs.append(float((model.predict(pca.transform(Xn)) == y[te]).mean()))
            rows.append({"dataset": "ORL-faces (PCA-100)", "seed": seed, "noise": noise,
                         "level": level, "train_noise": 0.0, "acc_1nn": float(np.mean(accs))})
            print("ORL", seed, noise, level, round(float(np.mean(accs)), 4), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "mlp_baseline.csv", index=False)
    print(df.groupby(["dataset", "noise", "level", "train_noise"]).acc_1nn.agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
