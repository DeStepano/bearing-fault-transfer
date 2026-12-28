"""Exploratory neural comparison on identical Paderborn harmonic features and group splits.
Fixed settings per run. The corpus has been reused during development. Does not overwrite the classical ensemble.
Run: python -m scripts.harmonic_mlp
"""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "2"
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from scripts.bag_check import inputs, grouped, CACHE
from src.models.harmonic import ring_inputs

torch.set_num_threads(2)
torch.manual_seed(42)


def fit_predict(x, y, fit, valid, ring, seed):
    keep = fit & ((y == 0) | (y == ring))
    data = np.log1p(np.maximum(x, 0))
    scaler = StandardScaler().fit(data[keep])
    z = torch.tensor(scaler.transform(data).clip(-3, 3), dtype=torch.float32)
    labels = torch.tensor((y[keep] == ring).astype(np.float32))
    train = z[keep]
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(174, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(32, 1),
    )
    pos = labels.sum().item()
    assert 0 < pos < len(labels)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(labels) - pos) / pos))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed)
    net.train()
    for _ in range(60):
        for idx in torch.randperm(len(train), generator=gen).split(64):
            opt.zero_grad()
            value = loss(net(train[idx]).squeeze(1), labels[idx])
            value.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(z[valid]).squeeze(1)).numpy()


def decode(s):
    return np.where(s.max(1) > 0.5, 1 + s.argmax(1), 0)


def measure(y, pred, m):
    for mode in sorted(np.unique(m)):
        k = m == mode
        good = k & (y == 0)
        bad = k & (y != 0)
        yield dict(
            mode=mode,
            specificity=(pred[good] == 0).mean(),
            sensitivity=(pred[bad] != 0).mean(),
            macro_f1=f1_score(y[k], pred[k], average="macro"),
            n=int(k.sum()),
        )


def run():
    print("Extracting the same harmonic feature vectors...", flush=True)
    ids, y, g, m, test, f = inputs()
    x = [ring_inputs(f, r)["extended"] for r in (1, 2)]
    print("Data:", len(ids), [a.shape for a in x], flush=True)
    rows = []
    for seed in (None, 42, 123, 2026):
        fold = grouped(g, y, seed) if seed is not None else test.astype(int)
        scores = np.zeros((len(ids), 2))
        for k in range(6) if seed is not None else [1]:
            valid = fold == k
            fit = ~valid
            assert set(g[fit]).isdisjoint(g[valid])
            for j in (0, 1):
                scores[valid, j] = fit_predict(
                    x[j], y, fit, valid, j + 1, 42 + k + j * 33
                )
        use = test if seed is None else np.ones(len(ids), bool)
        label = "original" if seed is None else str(seed)
        neural = scores[use]
        base = pd.read_csv(CACHE / f"bag_{label}.csv").set_index("id").loc[ids[use]]
        assert base.index.is_unique
        for column, expected in zip(
            ("true", "mode", "bearing", "fold"), (y, m, g, fold)
        ):
            np.testing.assert_array_equal(base[column], expected[use])
        classical = base[["inner", "outer"]].to_numpy()
        for method, s in (
            ("MLP", neural),
            ("Classical ensemble", classical),
            ("Equal score average (exploratory)", (neural + classical) / 2),
        ):
            rows.extend(
                dict(split=label, method=method, **r)
                for r in measure(y[use], decode(s), m[use])
            )
        pd.DataFrame(
            dict(
                id=ids[use],
                mode=m[use],
                bearing=g[use],
                true=y[use],
                inner=neural[:, 0],
                outer=neural[:, 1],
                pred=decode(neural),
                fold=fold[use],
            )
        ).to_csv(CACHE / f"mlp_{label}.csv", index=False)
        print(
            label,
            pd.DataFrame([r for r in rows if r["split"] == label]).to_string(
                index=False
            ),
            flush=True,
        )
        pd.DataFrame(rows).to_csv("reports/harmonic_mlp_metrics.csv", index=False)
    print(
        "CV average:",
        pd.DataFrame(rows)
        .query("split != 'original'")
        .groupby(["method", "mode"])[["specificity", "sensitivity", "macro_f1"]]
        .mean()
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    run()
