"""
Real vs surrogate delta R^2 comparison figure
Produces: figures/fig_real_vs_surrogate.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/results/surrogate_analysis.csv"
OUT  = ROOT / "figures"
OUT.mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import (BG, TEXT, EDGE, GRID_CLR, GRID_A, C_REAL, C_SURR,
                     FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND, FS_ANNOT)

df = pd.read_csv(DATA)

real = df[df["type"] == "real"]["delta_r2"].values
surrogate = df[df["type"] == "surrogate"]["delta_r2"].values


fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(10, 12), facecolor=BG)
for ax in (ax_a, ax_b):
    ax.set_facecolor(BG)
    ax.tick_params(colors=TEXT, labelsize=FS_TICK)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(EDGE)


# Panel a: overlaid density histograms
CLIP_LO, CLIP_HI = -1.5, 1.5
bins = np.linspace(CLIP_LO, CLIP_HI, 41)

real_clip = real[(real >= CLIP_LO) & (real <= CLIP_HI)]
surr_clip = surrogate[(surrogate >= CLIP_LO) & (surrogate <= CLIP_HI)]
n_real_out = len(real) - len(real_clip)
n_surr_out = len(surrogate) - len(surr_clip)

ax_a.hist(real_clip, bins=bins, density=True, color=C_REAL, alpha=0.65,
          label=f"Real (n={len(real)})", edgecolor="none")
ax_a.hist(surr_clip, bins=bins, density=True, color=C_SURR, alpha=0.45,
          label=f"Surrogate (n={len(surrogate)})", edgecolor="none")

ax_a.axvline(np.mean(real), color=C_REAL, lw=1.8, ls="-",
             label=f"Real mean = {np.mean(real):.3f}")
ax_a.axvline(np.mean(surrogate), color=C_SURR, lw=1.8, ls="-",
             label=f"Surr. mean = {np.mean(surrogate):.3f}")
ax_a.axvline(0, color=TEXT, lw=0.8, ls=":", alpha=0.5)

annot_lines = [
    "t(837) = -1.52,  p = .130,  d = -0.14",
]
if n_real_out or n_surr_out:
    annot_lines.append(
        f"Clipped: {n_real_out} real, {n_surr_out} surrogate outside "
        f"[{CLIP_LO}, {CLIP_HI}]"
    )
ax_a.text(0.03, 0.97, "\n".join(annot_lines),
          transform=ax_a.transAxes, va="top", ha="left",
          fontsize=FS_ANNOT, color=TEXT, alpha=0.85)

ax_a.set_xlabel(r"$\Delta R^2$  (VAR $-$ AR)", fontsize=FS_LABEL)
ax_a.set_ylabel("Density", fontsize=FS_LABEL)
ax_a.set_title(r"(a) Distribution of $\Delta R^2$: real vs surrogate",
               fontsize=FS_TITLE, pad=10)
ax_a.grid(alpha=GRID_A, color=GRID_CLR, axis="y")
leg_a = ax_a.legend(loc="upper right", frameon=False,
                    labelcolor=TEXT, fontsize=FS_LEGEND)


# Panel b: side by side boxplots by ensemble size
sizes = sorted(df["ensemble_size"].unique())
SPACING = 3.0
OFFSET  = 0.5
WIDTH   = 0.85

positions_real = [s * SPACING - OFFSET for s in range(len(sizes))]
positions_surr = [s * SPACING + OFFSET for s in range(len(sizes))]

data_real = [df[(df["type"] == "real") & (df["ensemble_size"] == s)]["delta_r2"].values
             for s in sizes]
data_surr = [df[(df["type"] == "surrogate") & (df["ensemble_size"] == s)]["delta_r2"].values
             for s in sizes]

def style_bp(bp, color):
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
        patch.set_edgecolor(EDGE)
        patch.set_linewidth(0.8)
    for element in ("whiskers", "caps"):
        for line in bp[element]:
            line.set_color(EDGE)
            line.set_linewidth(0.7)
    for line in bp["medians"]:
        line.set_color(EDGE)
        line.set_linewidth(1.2)

bp_r = ax_b.boxplot(data_real, positions=positions_real, widths=WIDTH,
                    showfliers=False, patch_artist=True, zorder=2)
bp_s = ax_b.boxplot(data_surr, positions=positions_surr, widths=WIDTH,
                    showfliers=False, patch_artist=True, zorder=2)
style_bp(bp_r, C_REAL)
style_bp(bp_s, C_SURR)

ax_b.axhline(0, color="red", lw=1.2, ls="--", alpha=0.7, zorder=1)

ax_b.set_ylim(-2.5, 1.5)
tick_centres = [(r + s) / 2 for r, s in zip(positions_real, positions_surr)]
ax_b.set_xticks(tick_centres)
ax_b.set_xticklabels([str(s) for s in sizes])
ax_b.set_xlabel("Ensemble size", fontsize=FS_LABEL)
ax_b.set_ylabel(r"$\Delta R^2$  (VAR $-$ AR)", fontsize=FS_LABEL)
ax_b.set_title(r"(b) $\Delta R^2$ by ensemble size: real vs surrogate",
               fontsize=FS_TITLE, pad=10)
ax_b.grid(alpha=GRID_A, color=GRID_CLR, axis="y")

leg_patches = [
    mpatches.Patch(facecolor=C_REAL, alpha=0.65, edgecolor=EDGE, label="Real"),
    mpatches.Patch(facecolor=C_SURR, alpha=0.65, edgecolor=EDGE, label="Surrogate"),
]
leg_b = ax_b.legend(handles=leg_patches, loc="lower right", frameon=False,
                    labelcolor=TEXT, fontsize=FS_LEGEND)


plt.tight_layout(pad=2.0)
fig.savefig(OUT / "fig_real_vs_surrogate.png", dpi=300,
            bbox_inches="tight", facecolor=BG)
plt.close(fig)
print("Saved fig_real_vs_surrogate.png")
