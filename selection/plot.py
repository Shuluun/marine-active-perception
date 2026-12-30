"""Regenerate budget.png with Matplotlib from the frozen summaries."""

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(Path(__file__).resolve().parent)
a = pd.read_csv("results.csv").query("budget=='joint' and method=='nested'")
navy, green, amber, slate = "#122f44", "#00756c", "#a74b23", "#50657a"
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.56))
fig.subplots_adjust(left=0.044, right=0.97, top=0.735, bottom=0.177, wspace=0.165)
for ax, (p, panel, lim) in zip(
    axes,
    [
        ("old", "Four Gulf clips   /   10 target IDs", 2),
        ("sites8", "Eight sites   /   28 target IDs", 4),
    ],
):
    z = a[a.panel == p].pivot(index="fraction", columns="policy", values="correct")
    ax.set_title(panel, loc="left", color=navy, fontsize=12, weight="bold", pad=10)
    ax.axvspan(1.82, 2.18, color="#e4f4ee")
    ax.set_ylim(-0.19, lim + 0.2)
    for k, color, mark, label, lw, offset in [
        ("random", slate, "", "Random mean", 1.4, 0),
        ("adaptive", amber, "^", "Planned composite", 1.95, -0.032),
        ("diversity", green, "o", "Diversity control", 2.5, 0.032),
    ]:
        ax.plot(
            np.arange(5) + offset,
            z[k],
            linestyle="--" if k == "random" else "-",
            marker=mark,
            markersize=6,
            color=color,
            linewidth=lw,
            label=label,
            markeredgewidth=0.7,
            markeredgecolor="white",
        )
    ax.set_xlim(-0.16, 4.18)
    ax.set_xticks(range(5), ["¼×", "½×", "1×", "2×", "4×"])
    ax.set_yticks(range(lim + 1))
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4e7", linewidth=0.8)
    ax.tick_params(axis="both", length=0, pad=6, labelsize=10, colors=slate)
    ax.get_xticklabels()[2].set_color(green)
    ax.get_xticklabels()[2].set_weight("bold")
fig.text(
    0.014, 0.942, "Correctly named fish IDs", fontsize=11.5, color=slate, va="center"
)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles[::-1],
    labels[::-1],
    loc="upper right",
    bbox_to_anchor=(0.994, 1.004),
    ncol=3,
    frameon=False,
    fontsize=10.3,
    labelcolor=navy,
    columnspacing=1.55,
)
fig.text(
    0.50,
    0.018,
    "Per-clip limits on both tracks and crop views   /   1× = original two-box allowance",
    ha="center",
    fontsize=10.4,
    color=slate,
)
fig.savefig("budget.png", dpi=195, bbox_inches="tight", pad_inches=0.055)
