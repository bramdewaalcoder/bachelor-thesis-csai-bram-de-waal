'''
AR vs VAR figures
Produces:
    figures/fig_ar_vs_var.png
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/results/ar_vs_var_results.csv"
OUT  = ROOT / "figures"
OUT.mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import (BG, TEXT, EDGE, GRID_CLR, GRID_A, AMBER, SIZE_CLR,
                     FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND, FS_ANNOT)

CLIP_LOW = -6.0

df = pd.read_csv(DATA)

fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(10, 13), facecolor=BG)
for ax in (ax_a, ax_b):
    ax.set_facecolor(BG)
    ax.tick_params(colors=TEXT, labelsize=FS_TICK)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(EDGE)


# Panel A: Scatter plot
clip_mask   = (df["ar_r2"] >= CLIP_LOW) & (df["var_r2"] >= CLIP_LOW)
n_clipped   = (~clip_mask).sum()
df_plot     = df[clip_mask].copy()
n_shown     = len(df_plot)

ax_a.axhline(0, color=TEXT, lw=0.5, alpha=0.3)
ax_a.axvline(0, color=TEXT, lw=0.5, alpha=0.3)

lim_vals = np.array([df_plot[["ar_r2", "var_r2"]].min().min() - 0.05,
                     df_plot[["ar_r2", "var_r2"]].max().max() + 0.05])
ax_a.plot(lim_vals, lim_vals, color=TEXT, lw=1.0, ls="--",
          alpha=0.6, label="AR = VAR", zorder=1)

for size, grp in df_plot.groupby("ensemble_size"):
    ax_a.scatter(
        grp["ar_r2"], grp["var_r2"],
        color=SIZE_CLR[size], alpha=0.75,
        edgecolors=EDGE, linewidths=0.4, s=60,
        label=str(size), zorder=3,
    )

if n_clipped:
    ax_a.text(0.03, 0.97, rf"{n_clipped} outlier(s) clipped ($R^2$ < {CLIP_LOW})",
              transform=ax_a.transAxes, va="top", ha="left",
              fontsize=FS_ANNOT, color=TEXT, alpha=0.7)

ax_a.set_aspect("equal")
ax_a.set_xlabel(r"AR  $R^2$", fontsize=FS_LABEL)
ax_a.set_ylabel(r"VAR  $R^2$", fontsize=FS_LABEL)
ax_a.set_title(f"(a) AR vs VAR per performer  (n = {n_shown} of {len(df)} shown)",
               fontsize=FS_TITLE, pad=10)
ax_a.grid(alpha=GRID_A, color=GRID_CLR)

leg = ax_a.legend(
    loc="lower right", frameon=False,
    labelcolor=TEXT, fontsize=FS_LEGEND,
    title="Ensemble size", title_fontsize=FS_LEGEND + 1,
)
leg.get_title().set_color(TEXT)


# Panel B boxplot delta_r2 by ensemble size 
Y_MIN, Y_MAX = -2.8, 2.2
sizes = sorted(df["ensemble_size"].unique())

groups = {s: df.loc[df["ensemble_size"] == s, "delta_r2"].values for s in sizes}

bp = ax_b.boxplot(
    [groups[s] for s in sizes],
    positions=sizes,
    widths=0.55,
    showfliers=False,
    patch_artist=True,
    zorder=2,
)
for patch, s in zip(bp["boxes"], sizes):
    patch.set_facecolor(SIZE_CLR[s])
    patch.set_alpha(0.55)
    patch.set_edgecolor(EDGE)
    patch.set_linewidth(0.8)
for element in ("whiskers", "caps", "medians"):
    for line in bp[element]:
        line.set_color(EDGE)
        line.set_linewidth(0.8)

rng = np.random.default_rng(42)
for s in sizes:
    vals = np.clip(groups[s], Y_MIN + 0.05, Y_MAX - 0.05)
    jitter = rng.uniform(-0.18, 0.18, size=len(vals))
    ax_b.scatter(s + jitter, vals,
                 color="#888888", alpha=0.35, s=22, zorder=1,
                 edgecolors="none")

for s in sizes:
    mean_val = np.clip(np.mean(groups[s]), Y_MIN + 0.05, Y_MAX - 0.05)
    ax_b.scatter(s, mean_val, marker="D", s=85,
                 color=AMBER, edgecolors=EDGE, linewidths=0.6, zorder=5)

ax_b.axhline(0, color="red", lw=1.2, ls="--", alpha=0.8,
             label=r"$\Delta R^2 = 0$", zorder=3)

ax_b.set_ylim(Y_MIN, Y_MAX)
ax_b.set_xticks(sizes)
ax_b.set_xticklabels([str(s) for s in sizes])
ax_b.set_xlabel("Ensemble size", fontsize=FS_LABEL)
ax_b.set_ylabel(r"$\Delta R^2$  (VAR $-$ AR)", fontsize=FS_LABEL)
ax_b.set_title("(b) Per-performer VAR advantage by ensemble size",
               fontsize=FS_TITLE, pad=10)
ax_b.grid(alpha=GRID_A, color=GRID_CLR, axis="y")

ax_b.text(0.02, 0.02,
          r"Diamonds: mean $\Delta R^2$ per ensemble size.  Points beyond $\pm 2.5$ clipped to plot edges.",
          transform=ax_b.transAxes, va="bottom", ha="left",
          fontsize=FS_ANNOT, color=TEXT, alpha=0.7)

leg_b = ax_b.legend(loc="upper right", frameon=False,
                    labelcolor=TEXT, fontsize=FS_LEGEND)


plt.tight_layout(pad=2.0)
fig.savefig(OUT / "fig_ar_vs_var.png", dpi=300,
            bbox_inches="tight", facecolor=BG)
plt.close(fig)
print("Saved fig_ar_vs_var.png")
