import pandas as pd, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot():
    a = pd.read_csv("reports/harmonic_mlp_metrics.csv")
    b = pd.read_csv("reports/harmonic_mlp_regularized_metrics.csv")
    cv = pd.concat([a, b])
    cv = (
        cv[cv.split != "original"]
        .groupby(["method", "mode"])[["specificity", "sensitivity", "macro_f1"]]
        .mean()
    )
    modes = ["N09_M07_F10", "N15_M07_F10", "N15_M01_F10", "N15_M07_F04"]
    labels = ["900", "1500\nбазовый", "1500\n0,1 Н·м", "1500\n400 Н"]
    methods = ["Classical ensemble", "MLP", "Compact MLP ensemble, fixed 0.5"]
    names = ["LR + Extra Trees", "MLP 64–32", "MLP 16–8 + early stopping"]
    colors = ["#244C94", "#E0823D", "#78A49B"]
    xx = np.arange(4)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), dpi=160, sharey=True)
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
                    v + 0.9,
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
        "reports/harmonic_mlp_regularized_comparison.png",
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(cv.loc[methods].to_string())


if __name__ == "__main__":
    plot()
