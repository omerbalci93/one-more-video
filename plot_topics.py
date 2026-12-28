"""Render development-only diagnostics. Never plot individual titles."""
import matplotlib.pyplot as plt
import pandas as pd
from embed_titles import PRIVATE
from prepare_history import ROOT


def draw():
    metrics = pd.read_csv(PRIVATE / "comparison.csv")
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    for ax, col, title in zip(axs, ["stability", "silhouette", "smallest_share"],
                              ["Agreement across seeds", "Silhouette score", "Smallest group"]):
        bars = ax.bar(metrics.k.astype(str), metrics[col], width=.6, color="#087E80")
        fmt = "{:.1%}" if col == "smallest_share" else "{:.3f}"
        ax.bar_label(bars, labels=[fmt.format(v) for v in metrics[col]], padding=4)
        ax.set_ylim(0, metrics[col].max()*1.3)
        ax.set_title(title, fontsize=11, color="#17324D", weight="bold")
        ax.set_xlabel("Number of clusters")
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Topic clustering on distinct development titles", weight="bold", color="#17324D")
    fig.savefig(ROOT / "topic_diagnostics.png", dpi=150)


if __name__ == "__main__":
    draw()
