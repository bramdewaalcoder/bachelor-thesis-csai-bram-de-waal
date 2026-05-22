"""
Granger causality figures.
Produces:
  figures/fig_granger_network.png
  figures/fig_granger_family_matrix.png
"""

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/results/granger_causality.csv"
OUT  = ROOT / "figures"
OUT.mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import (BG, TEXT, EDGE, GRID_CLR, GRID_A, AMBER, BLUE_UNI,
                     C_STR, C_WW, C_BR, NODE_TXT, FAMILY_COLOR, CMAP_HEAT,
                     FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND, FS_ANNOT,
                     FS_NODE, FS_NODELBL)

# Instrument metadata
FAMILY = {
    "vn": "strings", "va": "strings", "vc": "strings", "db": "strings",
    "fl": "woodwinds", "ob": "woodwinds", "cl": "woodwinds",
    "sax": "woodwinds", "bn": "woodwinds",
    "tpt": "brass", "hn": "brass", "tbn": "brass", "tba": "brass",
}
FULL_NAME = {
    "vn": "Violin",    "va": "Viola",      "vc": "Cello",
    "db": "D. Bass",   "fl": "Flute",      "ob": "Oboe",
    "cl": "Clarinet",  "sax": "Saxophone", "bn": "Bassoon",
    "tpt": "Trumpet",  "hn": "Horn",       "tbn": "Trombone",
    "tba": "Tuba",
}


def instr(performer):
    return performer.rsplit("_", 1)[0]



df = pd.read_csv(DATA)
df["instr_causing"] = df["causing"].apply(instr)
df["instr_caused"]  = df["caused"].apply(instr)
df["fam_causing"]   = df["instr_causing"].map(FAMILY)
df["fam_caused"]    = df["instr_caused"].map(FAMILY)

sig = df[df["significant"]].copy()


# Figure 1: Directed instrument network

def build_network(sig_df):
    agg = (
        sig_df.groupby(["instr_causing", "instr_caused"])
        .agg(count=("f_stat", "size"), maxF=("f_stat", "max"))
        .reset_index()
    )
    edge_set = set(zip(agg["instr_causing"], agg["instr_caused"]))
    agg["bidir"] = agg.apply(
        lambda r: (r["instr_caused"], r["instr_causing"]) in edge_set, axis=1
    )
    return agg


def circular_family_layout(nodes):
    """
    Each family occupies a 60-degree arc with 60-degree gaps.
      Strings:   310-10 deg  (upper-right)
      Woodwinds: 190–250 deg (lower-left)
      Brass:      70–130 deg (upper-left)
    """
    families = {"strings": [], "woodwinds": [], "brass": []}
    for n in sorted(nodes):
        families[FAMILY[n]].append(n)

    arc_centres = {"strings": 340, "woodwinds": 220, "brass": 100}
    span = math.radians(60)

    pos = {}
    for fam, members in families.items():
        n = len(members)
        if n == 0:
            continue
        centre = math.radians(arc_centres[fam])
        if n == 1:
            angles = [centre]
        else:
            angles = [centre - span / 2 + i * span / (n - 1) for i in range(n)]
        for instr_name, angle in zip(sorted(members), angles):
            pos[instr_name] = (math.cos(angle), math.sin(angle))
    return pos


def draw_network():
    agg = build_network(sig)
    nodes = set(agg["instr_causing"]) | set(agg["instr_caused"])

    degree = {n: 0 for n in nodes}
    for _, row in agg.iterrows():
        degree[row["instr_causing"]] += row["count"]
        degree[row["instr_caused"]]  += row["count"]

    pos = circular_family_layout(nodes)

    fig, ax = plt.subplots(figsize=(13, 11), facecolor=BG)
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")

    # edges
    count_vals = agg["count"].values
    w_min, w_max = 1.0, 6.0
    c_min, c_max = count_vals.min(), count_vals.max()

    for _, row in agg.iterrows():
        src, dst = row["instr_causing"], row["instr_caused"]
        if src not in pos or dst not in pos:
            continue
        w = w_min + (row["count"] - c_min) / max(c_max - c_min, 1) * (w_max - w_min)
        color = AMBER if row["bidir"] else BLUE_UNI
        rad   = 0.17  if row["bidir"] else 0.07

        ax.annotate(
            "",
            xy=pos[dst], xytext=pos[src],
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=w,
                connectionstyle=f"arc3,rad={rad}",
                mutation_scale=20,
                shrinkA=12,
                shrinkB=12,
            ),
        )

    # nodes
    base_size = 0.08
    deg_vals = list(degree.values())
    d_min, d_max = min(deg_vals), max(deg_vals)

    for node in nodes:
        x, y = pos[node]
        fam   = FAMILY[node]
        color = FAMILY_COLOR[fam]
        r = base_size + 0.04 * (degree[node] - d_min) / max(d_max - d_min, 1)

        circle = plt.Circle((x, y), r, color=color, zorder=3,
                             edgecolor=EDGE, linewidth=0.5)
        ax.add_patch(circle)

        ax.text(x, y, node, ha="center", va="center",
                fontsize=FS_NODE, fontweight="bold", color=NODE_TXT, zorder=4)

        angle = math.atan2(y, x)
        offset = r + 0.07
        ax.text(x + offset * math.cos(angle),
                y + offset * math.sin(angle),
                FULL_NAME.get(node, node),
                ha="center", va="center",
                fontsize=FS_NODELBL, fontstyle="italic", color=TEXT, zorder=4)

    # title
    ax.set_title(
        "Significant Granger-causal relations at the instrument level\n"
        r"$\it{edge\ width\ proportional\ to\ count\ of\ significant\ pairs"
        r"\ across\ pieces\ (n = 63\ at\ \alpha = .05)}$",
        color=TEXT, fontsize=FS_TITLE, pad=16,
    )

    # legends
    fam_patches = [
        mpatches.Patch(color=C_STR, label="Strings"),
        mpatches.Patch(color=C_WW,  label="Woodwinds"),
        mpatches.Patch(color=C_BR,  label="Brass"),
    ]
    leg1 = ax.legend(handles=fam_patches, loc="lower left",
                     frameon=False, fontsize=FS_LEGEND,
                     labelcolor=TEXT, title="Instrument family",
                     title_fontsize=FS_LEGEND + 1)
    leg1.get_title().set_color(TEXT)
    ax.add_artist(leg1)

    edge_patches = [
        mpatches.Patch(color=AMBER,    label="Bidirectional"),
        mpatches.Patch(color=BLUE_UNI, label="Unidirectional"),
    ]
    leg2 = ax.legend(handles=edge_patches, loc="lower right",
                     frameon=False, fontsize=FS_LEGEND,
                     labelcolor=TEXT, title="Edge type",
                     title_fontsize=FS_LEGEND + 1)
    leg2.get_title().set_color(TEXT)

    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)

    fig.savefig(OUT / "fig_granger_network.png", dpi=300,
                bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("Saved fig_granger_network.png")


# Figure 2: Family heatmap

def draw_heatmap():
    families = ["strings", "woodwinds", "brass"]

    tested = pd.DataFrame(0, index=families, columns=families)
    for piece, grp in df.groupby("piece"):
        for _, r1 in grp.drop_duplicates("causing").iterrows():
            for _, r2 in grp.drop_duplicates("caused").iterrows():
                if r1["causing"] == r2["caused"]:
                    continue
                f1 = FAMILY.get(instr(r1["causing"]))
                f2 = FAMILY.get(instr(r2["caused"]))
                if f1 and f2:
                    tested.loc[f1, f2] += 1

    sig_counts = pd.DataFrame(0, index=families, columns=families)
    for _, row in sig.iterrows():
        f1 = row["fam_causing"]
        f2 = row["fam_caused"]
        if f1 in families and f2 in families:
            sig_counts.loc[f1, f2] += 1

    pct = (sig_counts / tested.replace(0, np.nan) * 100).fillna(0)
    vmax = max(pct.values.max(), 30)

    cmap = LinearSegmentedColormap.from_list("granger", CMAP_HEAT)

    fig, ax = plt.subplots(figsize=(9, 7.5), facecolor=BG)
    ax.set_facecolor(BG)

    im = ax.imshow(pct.values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")

    for i, fam_r in enumerate(families):
        for j, fam_c in enumerate(families):
            p  = pct.loc[fam_r, fam_c]
            s  = int(sig_counts.loc[fam_r, fam_c])
            t  = int(tested.loc[fam_r, fam_c])
            txt_color = "#ffffff" if p > vmax * 0.45 else TEXT
            ax.text(j, i, f"{p:.1f}%\n{s}/{t}",
                    ha="center", va="center", fontsize=FS_LABEL,
                    color=txt_color, fontweight="bold")

    ax.set_xticks(range(len(families)))
    ax.set_yticks(range(len(families)))
    ax.set_xticklabels([f.capitalize() for f in families], color=TEXT, fontsize=FS_TICK)
    ax.set_yticklabels([f.capitalize() for f in families], color=TEXT, fontsize=FS_TICK)
    ax.set_xlabel("Caused family",  color=TEXT, fontsize=FS_LABEL, labelpad=10)
    ax.set_ylabel("Causing family", color=TEXT, fontsize=FS_LABEL, labelpad=10)
    for spine in ax.spines.values():
        spine.set_edgecolor(EDGE)
    ax.tick_params(colors=TEXT, labelsize=FS_TICK)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=TEXT, labelsize=FS_TICK)
    cbar.outline.set_edgecolor(EDGE)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT)
    cbar.set_label("% significant pairs", color=TEXT, fontsize=FS_LABEL)
    cbar.ax.axhline(5 / vmax, color="red", linewidth=1.5, linestyle="--")
    cbar.ax.text(1.6, 5 / vmax, "chance\n(5%)", color="red",
                 fontsize=FS_ANNOT, va="center", transform=cbar.ax.transAxes)

    ax.set_title(
        "Granger causality by instrument family\n"
        r"$\it{cells:\ \%\ significant\ pairs\ /\ (sig/tested);\ "
        r"red\ dashed\ line\ =\ chance\ rate\ (5\%)}$",
        color=TEXT, fontsize=FS_TITLE, pad=14,
    )

    fig.savefig(OUT / "fig_granger_family_matrix.png", dpi=300,
                bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("Saved fig_granger_family_matrix.png")


if __name__ == "__main__":
    draw_network()
    draw_heatmap()
