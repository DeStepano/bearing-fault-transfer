"""Group-validated compact MLP ensemble (exploratory second DL attempt).
Outer test groups never participate in scaling, training, early stopping or threshold selection.
"""

from scripts.harmonic_mlp import CACHE, inputs, grouped, measure, ring_inputs
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from scripts.bag_check import subsets
import copy


def train_one(x, y, fit, valid, holdout, ring, seed):
    keep = fit & ((y == 0) | (y == ring))
    vkeep = valid & ((y == 0) | (y == ring))
    data = np.log1p(np.maximum(x, 0))
    scaler = StandardScaler().fit(data[keep])
    z = torch.tensor(scaler.transform(data).clip(-3, 3), dtype=torch.float32)
    xt = z[keep]
    xv = z[vkeep]
    yt = torch.tensor((y[keep] == ring).astype(np.float32))
    yv = torch.tensor((y[vkeep] == ring).astype(np.float32))
    pos = yt.sum().item()
    assert pos > 0 and len(yt) > pos and len(yv) > 0
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(174, 16),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(16, 8),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(8, 1),
    )
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(yt) - pos) / pos))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.1)
    gen = torch.Generator().manual_seed(seed)
    best = float("inf")
    best_state = None
    best_ep = 0
    for ep in range(1, 51):
        net.train()
        for idx in torch.randperm(len(yt), generator=gen).split(64):
            opt.zero_grad()
            value = loss(net(xt[idx]).squeeze(1), yt[idx])
            value.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = loss(net(xv).squeeze(1), yv).item()
        if vl < best - 1e-4:
            best = vl
            best_state = copy.deepcopy(net.state_dict())
            best_ep = ep
        elif ep - best_ep >= 6:
            break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return tuple(
            torch.sigmoid(net(z[k]).squeeze(1)).numpy() for k in (valid, holdout)
        ), best_ep


def decode_threshold(s, t):
    return np.where(s.max(1) > t, 1 + s.argmax(1), 0)


def threshold_from_inner(s, y, m):
    # Choose one threshold by grouped inner held-out predictions only.
    candidates = []
    for t in np.arange(0.40, 0.81, 0.05):
        p = decode_threshold(s, t)
        met = list(measure(y, p, m))
        worst = min(min(a["sensitivity"], a["specificity"]) for a in met)
        f = np.mean([a["macro_f1"] for a in met])
        candidates.append((min(worst, 0.9), f, -abs(t - 0.5), float(t)))
    return max(candidates)[-1]


def run():
    print("Extracting harmonic feature vectors...", flush=True)
    ids, y, g, m, test, f = inputs()
    x = [ring_inputs(f, r)["extended"] for r in (1, 2)]
    rows = []
    diagnostics = []
    for seed in (None, 42, 123, 2026):
        fold = grouped(g, y, seed) if seed is not None else test.astype(int)
        pred = np.zeros(len(ids), int)
        scores = np.zeros((len(ids), 2))
        fixed = np.zeros(len(ids), int)
        label = "original" if seed is None else str(seed)
        for k in range(6) if seed is not None else [1]:
            outer = fold == k
            fit = ~outer
            assert set(g[outer]).isdisjoint(g[fit])
            oof = np.full((len(ids), 2), np.nan)
            test_members = []
            for i, part in enumerate(list(subsets(g, y, fit))[1:]):
                v = fit & ~part
                assert set(g[v]).isdisjoint(g[part])
                assert not np.any(part & outer) and np.isnan(oof[v]).all()
                z = np.zeros((outer.sum(), 2))
                for j in range(2):
                    (vv, tt), epoch = train_one(
                        x[j], y, part, v, outer, j + 1, 42 + k * 100 + i * 7 + j
                    )
                    oof[v, j] = vv
                    z[:, j] = tt
                    diagnostics.append(
                        dict(
                            split=label, fold=k, member=i, ring=j + 1, best_epoch=epoch
                        )
                    )
                test_members.append(z)
            assert np.isfinite(oof[fit]).all() and np.isnan(oof[outer]).all()
            t = threshold_from_inner(oof[fit], y[fit], m[fit])
            scores[outer] = np.mean(test_members, axis=0)
            pred[outer] = decode_threshold(scores[outer], t)
            fixed[outer] = decode_threshold(scores[outer], 0.5)
            print(
                label,
                k,
                "threshold",
                round(t, 2),
                "members",
                len(test_members),
                flush=True,
            )
        use = test if seed is None else np.ones(len(ids), bool)
        for meth, p in (
            ("Compact MLP ensemble, inner threshold", pred),
            ("Compact MLP ensemble, fixed 0.5", fixed),
        ):
            rows.extend(
                dict(split=label, method=meth, **r)
                for r in measure(y[use], p[use], m[use])
            )
        pd.DataFrame(rows).to_csv(
            "reports/harmonic_mlp_regularized_metrics.csv", index=False
        )
        pd.DataFrame(diagnostics).to_csv(
            "reports/harmonic_mlp_regularized_epochs.csv", index=False
        )
        pd.DataFrame(
            dict(
                id=ids[use],
                mode=m[use],
                bearing=g[use],
                true=y[use],
                inner=scores[use, 0],
                outer=scores[use, 1],
                pred=pred[use],
                fixed=fixed[use],
                fold=fold[use],
            )
        ).to_csv(CACHE / f"mlp_regularized_{label}.csv", index=False)
        print(
            pd.DataFrame([r for r in rows if r["split"] == label]).to_string(
                index=False
            ),
            flush=True,
        )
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
