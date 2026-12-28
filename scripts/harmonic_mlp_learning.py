"""Learning-curve diagnostic for the MLP; uses physical train/validation groups only."""

from scripts.harmonic_mlp import CACHE, inputs, ring_inputs
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_curve():
    ids, y, g, m, test, f = inputs()
    with np.load(CACHE.parent / "regimes.npz") as d:
        split = d["split"]
        assert np.array_equal(d["ids"], ids)
    fit = split == "train"
    val = split == "val"
    assert set(g[fit]).isdisjoint(g[val]) and not np.any((fit | val) & test)
    print(
        "TRAIN",
        fit.sum(),
        len(set(g[fit])),
        "VAL",
        val.sum(),
        len(set(g[val])),
        flush=True,
    )
    rows = []
    for j, ring in enumerate((1, 2)):
        x = ring_inputs(f, ring)["extended"]
        a = fit & ((y == 0) | (y == ring))
        b = val & ((y == 0) | (y == ring))
        data = np.log1p(np.maximum(x, 0))
        scaler = StandardScaler().fit(data[a])
        z = torch.tensor(scaler.transform(data).clip(-3, 3), dtype=torch.float32)
        train = z[a]
        valid = z[b]
        yt = torch.tensor((y[a] == ring).astype(np.float32))
        yv = torch.tensor((y[b] == ring).astype(np.float32))
        seed = 42 + j * 33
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
        pos = yt.sum().item()
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(yt) - pos) / pos))
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
        gen = torch.Generator().manual_seed(seed)
        for epoch in range(1, 61):
            net.train()
            for idx in torch.randperm(len(train), generator=gen).split(64):
                opt.zero_grad()
                v = loss(net(train[idx]).squeeze(1), yt[idx])
                v.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                rows.append(
                    dict(
                        ring=ring,
                        epoch=epoch,
                        train_loss=loss(net(train).squeeze(1), yt).item(),
                        validation_loss=loss(net(valid).squeeze(1), yv).item(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv("reports/harmonic_mlp_learning.csv", index=False)
    print(
        df.groupby("ring").agg(
            {
                "train_loss": ["first", "last"],
                "validation_loss": ["first", "last", "min"],
            }
        ),
        flush=True,
    )
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), dpi=160, sharey=True)
    for i, ax in enumerate(axs):
        q = df[df.ring == i + 1]
        ax.plot(q.epoch, q.train_loss, color="#244C94", lw=2.8, label="Train")
        ax.plot(q.epoch, q.validation_loss, color="#E0823D", lw=2.8, label="Validation")
        ax.set_title(
            ["Внутреннее кольцо", "Наружное кольцо"][i],
            fontsize=16,
            fontweight="bold",
            color="#142E64",
        )
        ax.set_xlabel("Эпоха")
        ax.set_xlim(1, 60)
        ax.grid(alpha=0.18)
        ax.legend(loc="upper right", frameon=False)
    axs[0].set_ylabel("Взвешенная BCE loss")
    fig.tight_layout()
    fig.savefig(
        "reports/harmonic_mlp_learning.png",
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    metrics = pd.read_csv("reports/harmonic_mlp_metrics.csv")
    cv = (
        metrics[metrics.split != "original"]
        .groupby(["method", "mode"])[["specificity", "sensitivity", "macro_f1"]]
        .mean()
    )
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), dpi=160, sharey=True)
    modes = ["N09_M07_F10", "N15_M07_F10", "N15_M01_F10", "N15_M07_F04"]
    labels = ["900", "1500\nбазовый", "1500\n0,1 Н·м", "1500\n400 Н"]
    methods = ["Classical ensemble", "MLP", "Equal score average (exploratory)"]
    names = ["LR + Extra Trees", "MLP", "Гибрид 1:1"]
    colors = ["#244C94", "#E0823D", "#78A49B"]
    xx = np.arange(4)
    for ax, metric, title in zip(
        axs, ["specificity", "sensitivity"], ["Специфичность", "Чувствительность"]
    ):
        for k, (method, name, color) in enumerate(zip(methods, names, colors)):
            vals = [100 * cv.loc[(method, mode), metric] for mode in modes]
            bars = ax.bar(
                xx + (k - 1) * 0.235, vals, width=0.22, label=name, color=color
            )
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.7,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.axhline(90, color="#9B2F36", linestyle="--", lw=1.4)
        ax.set_xticks(xx, labels)
        ax.set_ylim(0, 112)
        ax.set_title(title, fontsize=16, color="#142E64", fontweight="bold")
        ax.grid(axis="y", alpha=0.17)
        ax.set_ylabel("%")
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(
        "reports/harmonic_mlp_comparison.png",
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


if __name__ == "__main__":
    run_curve()
