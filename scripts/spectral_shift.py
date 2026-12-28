"""Paired spectral comparison for the original shift pilot. No training."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.diagnose import spectral_features
from src.data import catalog as c
from src.models.spectral import SpectralAdapter

MODES = (c.BASELINE_CONDITION, c.FORCE_SHIFT_CONDITION)
SEEDS = (42, 123, 2026)


def profiles(x):
    # [bearing, force, repeat, block, sensor, sample] -> [bearing, force, sensor, band]
    _, shape = spectral_features(x.reshape(-1, 16, 3, 512))
    return np.median(shape.reshape(len(c.VAL_BEARINGS), 2, 20, 3, 16), axis=2)


def distances(profiles):
    return np.linalg.norm(profiles[:, 0] - profiles[:, 1], axis=-1)


@torch.inference_mode()
def analyze():
    with np.load("outputs/upload/paderborn_dev.npz") as d:
        pos = {rid: i for i, rid in enumerate(d["ids"])}
        indices = [pos[f"paderborn:{b}:{mode}:{n:02}"]
                   for b in c.VAL_BEARINGS for mode in MODES for n in range(1, 21)]
        assert (d["split"][indices] == "val").all()
        x = d["x"][indices]
    raw = profiles(x)
    blocks = torch.from_numpy(x).flatten(0, 1)
    corrected = []
    for seed in SEEDS:
        model = SpectralAdapter().eval()
        state = torch.load(f"outputs/kaggle/shift_S_{seed}.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state["adapter"])
        y = torch.cat([model(batch) for batch in blocks.split(128)])
        corrected.append(profiles(y.numpy().reshape(x.shape)))
    before = distances(raw)
    after = np.stack([distances(p) for p in corrected])
    assert np.isfinite(after).all()
    with open("reports/spectral_shift.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["bearing", "channel", "before", *[f"after_{s}" for s in SEEDS], "after_mean"])
        for i, bearing in enumerate(c.VAL_BEARINGS):
            for j, channel in enumerate(c.CHANNELS):
                writer.writerow([bearing, channel, before[i,j], *after[:,i,j], after[:,i,j].mean()])
    print("before", before.mean(0), "after", after.mean((0, 1)), "by seed", after.mean(1))
    print("reduced", (after.mean(0) < before).sum(0))
    return raw, corrected[0], before, after


def plot(raw, adapted, before, after):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), gridspec_kw={"width_ratios":[1,1,1.1]})
    fig.subplots_adjust(top=.73, bottom=.23, left=.06, right=.985, wspace=.32)
    fig.suptitle("Меняет ли адаптер разницу между нагрузками?", x=.06, ha="left",
                 fontsize=19, weight="bold")
    fig.text(.06,.856,"Вибрация  ·  1500 об/мин  ·  0,7 Н·м  ·  20 записей на режим  ·  Paderborn")
    i = c.VAL_BEARINGS.index("KI05")
    axes[0].sharey(axes[1])
    for ax, data, title in zip(axes, (raw, adapted), ("KI05  /  до коррекции", "KI05  /  после, seed 42")):
        for j, (color, name) in enumerate([("#6636b5","1000 Н"),("#008778","400 Н")]):
            ax.plot(np.arange(1,17), data[i,j,0], lw=2.4, label=name, color=color)
        ax.set_title(title, loc="left", pad=12)
        ax.set_xticks([1,4,8,12,16])
        ax.set_xlabel("Полоса спектра (шаг 375 Гц)")
    axes[0].set_ylabel("Центрированный ln энергии")
    ax = axes[2]
    idx = np.arange(len(c.VAL_BEARINGS))
    ax.barh(idx+.18,before[:,0],.34,color="#78869d",label="До")
    ax.barh(idx-.18,after[:,:,0].mean(0),.34,color="#164d70",label="После, среднее по 3 запускам")
    ax.set_yticks(idx, c.VAL_BEARINGS)
    ax.set_title("Расстояние между профилями", loc="left", pad=12)
    ax.set_xlabel("Меньше — профили ближе")
    for a in axes:
        a.spines[["top","right","left"]].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis="x" if a is ax else "y", alpha=.2)
    handles = [a.get_legend_handles_labels() for a in (axes[0], axes[2])]
    fig.legend(*[sum(seq, []) for seq in zip(*handles)], ncol=4, loc="lower center", frameon=False)
    fig.savefig("reports/spectral_shift.svg", metadata={"Date": None})
    fig.savefig("outputs/spectral_shift.png", dpi=85)


if __name__ == "__main__":
    plot(*analyze())
