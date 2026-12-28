"""Render measured vibration profiles and gains from a fixed pilot checkpoint."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch

from scripts.diagnose import spectral_features
from src.models.spectral import SpectralAdapter


@torch.inference_mode()
def main():
    model = SpectralAdapter()
    model.load_state_dict(torch.load("outputs/kaggle/main_S_42.pt", map_location="cpu",
                                     weights_only=True)["adapter"])
    with np.load("outputs/upload/paderborn_dev.npz") as data:
        x = data["x"]
        ids = data["ids"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
    bands = np.arange(1, 17)
    for b, color, label in [("K002", "#008777", "K002 · норма (обучение)"),
                            ("KI17", "#335aaa", "KI17 · дефект (валидация)"),
                            ("KI05", "#cc501b", "KI05 · дефект (валидация)")]:
        samples = x[[f":{b}:N15_M07_F10:" in r for r in ids], :, :1, :]
        assert samples.shape == (20, 16, 1, 512)
        blocks = torch.from_numpy(samples).flatten(0, 1)
        corrected, gains = model(blocks, torch.ones(blocks.shape[:2], dtype=torch.bool), True)
        before = spectral_features(samples)[1][:, 0]
        after = spectral_features(corrected.numpy().reshape(samples.shape))[1][:, 0]
        avg = gains.reshape(20, 16, 16).mean(1).numpy()
        for ax, values in zip(axes, [before, avg, after]):
            ax.plot(bands, np.median(values, axis=0), color=color, label=label, lw=2.2,
                    linestyle="--" if b == "K002" else "-")
        print(b, "median gain range", np.median(avg, axis=0).min(), np.median(avg, axis=0).max())
    axes[1].axhline(1, color="#777777", linestyle=":", zorder=0)
    axes[0].sharey(axes[2])
    for ax, title in zip(axes, ["До адаптации", "Множитель амплитуды", "После адаптации"]):
        ax.set_title(title, fontsize=13, loc="left", pad=10)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.set_xticks([1,4,8,12,16])
        ax.set_xlim(0.8,16.2)
        ax.grid(axis="y", alpha=.25)
        ax.set_xlabel("Номер полосы")
    axes[0].set_ylabel("Центрированный ln энергии")
    fig.subplots_adjust(top=.74, bottom=.24, left=.065, right=.98, wspace=.25)
    fig.suptitle("Как адаптер меняет спектр вибрации", x=.065, ha="left", fontsize=18, weight="bold")
    fig.text(.065, .865, "1500 об/мин  ·  0,7 Н·м  ·  1000 Н  ·  20 записей на подшипник  ·  375 Гц на полосу  ·  S, seed 42")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(Path("reports/adapter.svg"), metadata={"Date": None})
    fig.savefig("outputs/adapter.png", dpi=95)


if __name__ == "__main__":
    main()
