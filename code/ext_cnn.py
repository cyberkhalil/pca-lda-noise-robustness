"""Convolutional baseline with PyTorch on UCI 8x8 digits and MNIST."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import ext_common as ec

torch.set_num_threads(4)
DEVICE = "cpu"


class CNN(nn.Module):
    def __init__(self, hw, n_classes=10):
        super().__init__()
        self.hw = hw
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        h = hw // 4
        self.fc = nn.Linear(32 * h * h, n_classes)

    def forward(self, x):
        x = x.view(-1, 1, self.hw, self.hw)
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        return self.fc(x.flatten(1))


def train_cnn(X, y, hw, epochs, seed, lr=1e-3, wd=1e-4, batch=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CNN(hw).to(DEVICE)
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    dl = DataLoader(ds, batch_size=batch, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot += float(loss) * len(xb)
        print(f"  epoch {ep + 1}/{epochs} loss {tot / len(X):.4f}", flush=True)
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    out = []
    for i in range(0, len(X), 512):
        xb = torch.tensor(X[i:i + 512], dtype=torch.float32)
        out.append(model(xb).argmax(1).numpy())
    return np.concatenate(out)


def evaluate(model, Xte, yte, noise, level, rng, n_rep):
    accs = []
    for _ in range(1 if level == 0 else n_rep):
        Xn = Xte if level == 0 else ec.NOISE[noise](Xte, level, rng)
        accs.append(float((predict(model, Xn) == yte).mean()))
    return float(np.mean(accs))


def main():
    rows = []
    # ---------------- UCI ----------------
    Xtr, ytr, Xte, yte = ec.load_uci()
    settings = [("clean", 0.0, 0.0), ("gaussian", 0.2, 0.0), ("gaussian", 0.3, 0.0),
                ("gaussian", 0.3, 0.2), ("saltpepper", 0.2, 0.0)]
    for seed in range(3):
        for noise, level, aug in settings:
            rng = np.random.default_rng(seed)
            if aug > 0:
                Xa = np.vstack([Xtr] + [ec.gaussian_noise(Xtr, aug, rng) for _ in range(3)])
                ya = np.tile(ytr, 4)
            else:
                Xa, ya = Xtr, ytr
            print(f"UCI seed {seed} train_noise {aug}", flush=True)
            model = train_cnn(Xa, ya, 8, epochs=30, seed=seed)
            acc = evaluate(model, Xte, yte, noise, level, np.random.default_rng(1000 + seed), 10)
            rows.append({"dataset": "UCI-8x8", "seed": seed, "noise": noise, "level": level,
                         "train_noise": aug, "acc": acc})
            print(f"  -> {noise} {level} acc {acc:.4f}", flush=True)

    # ---------------- MNIST ----------------
    Xtr, ytr, Xte, yte = ec.load_mnist(n_train=10000, n_test=2000)
    for seed in range(2):
        print(f"MNIST seed {seed}", flush=True)
        model = train_cnn(Xtr, ytr, 28, epochs=8, seed=seed)
        for noise, level in [("clean", 0.0), ("gaussian", 0.2), ("gaussian", 0.3), ("gaussian", 0.5)]:
            acc = evaluate(model, Xte, yte, noise, level, np.random.default_rng(2000 + seed), 5)
            rows.append({"dataset": "MNIST-28x28", "seed": seed, "noise": noise, "level": level,
                         "train_noise": 0.0, "acc": acc})
            print(f"  -> {noise} {level} acc {acc:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(ec.RESULTS / "cnn_baseline.csv", index=False)
    print(df.groupby(["dataset", "noise", "level", "train_noise"]).acc.agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
