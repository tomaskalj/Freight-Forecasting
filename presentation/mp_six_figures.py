"""
Market potential figures for the six study commodities, repo figure style.
Run from repo root. argv[1] = dir with six_by_alpha.csv / six_summary.csv, argv[2] = output dir.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from freight_generation import load_census_data, load_states_metadata
from generate_figures import TEXT_PRIMARY, TEXT_SECONDARY, _style_axes
from generate_forecast_figures import SERIES_COLORS, STATE_EDGE, _map_axes, load_state_shapes
from get_distances import great_circle_distances, load_population_centers
from market_potential import SIGNIFICANCE, market_potential

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
NS_COLOR = "#bbbbbb"
SEQUENTIAL = mcolors.LinearSegmentedColormap.from_list(
    "mp_blues", ["#eef5fd", "#b6d5f8", "#6aa9ee", "#2370cd", "#0e3d7e"])
d = pd.read_csv(DATA / "six_by_alpha.csv")
summary = pd.read_csv(DATA / "six_summary.csv")
LABEL = {1: "Live animals/fish", 21: "Pharmaceuticals", 28: "Paper articles", 31: "Nonmetal min. prods.",
         32: "Base metals", 35: "Electronics"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def title(fig, text, sub=None):
    fig.suptitle(text, fontsize=13, color=TEXT_PRIMARY, x=0.01, y=0.995, ha="left")
    if sub:
        fig.text(0.01, 0.93, sub, fontsize=9, color=TEXT_SECONDARY, ha="left")


def tag(alpha):
    return f"a{str(alpha).replace('.', '')}"


state_to_code, _ = load_states_metadata()
state_codes = list(state_to_code.values())
population = load_census_data(state_to_code).set_index("StateCode")["2022"].astype(float).reindex(state_codes)
distances = great_circle_distances(load_population_centers(state_codes))
states, _ = load_state_shapes(state_codes)

for alpha in (0.5, 2.0):
    # ---- map ----
    rel = market_potential(distances, population, alpha)
    rel = rel / rel.median()
    if alpha < 1:
        norm, ticks, extend = mcolors.LogNorm(vmin=0.4, vmax=1.3), [0.5, 0.75, 1, 1.25], "neither"
    else:
        norm, ticks, extend = mcolors.LogNorm(vmin=1 / 6, vmax=6), [0.25, 0.5, 1, 2, 4], "both"
    fig, ax = plt.subplots(figsize=(10, 6))
    states.join(rel.rename("value")).plot(column="value", ax=ax, cmap=SEQUENTIAL, norm=norm,
                                          edgecolor=STATE_EDGE, linewidth=0.4)
    _map_axes(ax)
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQUENTIAL, norm=norm), ax=ax, orientation="horizontal",
                        fraction=0.04, pad=0.02, shrink=0.55, extend=extend)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels(["median" if t == 1 else (f"×{t:g}" if t > 1 else (f"÷{1 / t:g}" if t <= 0.5 else f"×{t:g}"))
                         for t in ticks])
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    cbar.outline.set_visible(False)
    cbar.set_label(f"Market potential relative to the median state (α = {alpha:g})", fontsize=10,
                   color=TEXT_PRIMARY)
    title(fig, f"Market potential, α = {alpha:g}: population of all other states, discounted by distance")
    save(fig, f"map_market_potential_{tag(alpha)}.png")

    # ---- elasticities + held-out R² (one figure, two panels) ----
    a = d[d["alpha"] == alpha].set_index("sctg2").loc[list(LABEL)].iloc[::-1]
    y = np.arange(len(a))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    sig = (a["p"] < SIGNIFICANCE).to_numpy()
    colors = np.where(sig, SERIES_COLORS[0], NS_COLOR)
    ax1.hlines(y, a["ci_low"], a["ci_high"], color=colors, linewidth=2.5)
    ax1.scatter(a["mp_elasticity"], y, color=colors, s=50, zorder=3, edgecolor="white", linewidth=1)
    for yi, (est, p) in enumerate(zip(a["mp_elasticity"], a["p"])):
        ax1.annotate(f"{est:.2f}" + ("" if p < SIGNIFICANCE else " (n.s.)"), (est, yi), xytext=(0, 7),
                     textcoords="offset points", ha="center", fontsize=8, color=TEXT_SECONDARY)
    ax1.axvline(0, color="#888888", linewidth=1)
    ax1.set_yticks(y)
    ax1.set_yticklabels([LABEL[c] for c in a.index], fontsize=10)
    ax1.set_xlabel("Market potential elasticity (95% CI)", fontsize=10)
    ax1.set_title("Effect on interstate attractions", fontsize=11, color=TEXT_PRIMARY, loc="left")
    _style_axes(ax1)
    ax1.grid(axis="y", visible=False)
    ax1.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    h = 0.38
    ax2.barh(y + h / 2, a["loo_r2_tons_without_mp"], h, color=NS_COLOR, edgecolor="white",
             label="Without market potential")
    ax2.barh(y - h / 2, a["loo_r2_tons_with_mp"], h, color=SERIES_COLORS[0], edgecolor="white",
             label="With market potential")
    for yi, (v0, v1) in enumerate(zip(a["loo_r2_tons_without_mp"], a["loo_r2_tons_with_mp"])):
        ax2.text(v0 + 0.01, yi + h / 2, f"{v0:.2f}", va="center", fontsize=8, color=TEXT_SECONDARY)
        ax2.text(v1 + 0.01, yi - h / 2, f"{v1:.2f}", va="center", fontsize=8, color=TEXT_PRIMARY)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 0.9)
    ax2.set_xlabel("Held-out R² in tons (leave one state out)", fontsize=10)
    ax2.set_title("Out-of-sample accuracy", fontsize=11, color=TEXT_PRIMARY, loc="left")
    _style_axes(ax2)
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax2.legend(fontsize=9, frameon=False, labelcolor=TEXT_PRIMARY, loc="upper right")
    s = summary.set_index("alpha").loc[alpha]
    title(fig, f"Market potential, α = {alpha:g}: significant for {int(s.n_sig_pos)} of 6 commodities; "
               f"median held-out R² {s.med_loo_without:.2f} → {s.med_loo_with:.2f}",
          "PPML, interstate attractions, 49 contiguous states; controls for population, manufacturing share "
          "and land area")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, f"mp_six_results_{tag(alpha)}.png")

# ---- alpha scan ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
sm = summary.sort_values("alpha")
ax1.bar([f"{a:g}" for a in sm["alpha"]], sm["n_sig_pos"], color=SERIES_COLORS[0], edgecolor="white", width=0.6)
for i, v in enumerate(sm["n_sig_pos"]):
    ax1.text(i, v + 0.1, str(int(v)), ha="center", fontsize=9, color=TEXT_PRIMARY)
ax1.set_ylim(0, 6.8)
ax1.set_xlabel("Distance decay α", fontsize=10)
ax1.set_ylabel("Commodities (of 6)", fontsize=10)
ax1.set_title("Significant positive effect", fontsize=11, color=TEXT_PRIMARY, loc="left")
_style_axes(ax1)
ax2.plot(sm["alpha"], sm["med_loo_with"], color=SERIES_COLORS[0], linewidth=2, marker="o", markersize=8,
         markeredgecolor="white", markeredgewidth=2, label="With market potential")
ax2.axhline(sm["med_loo_without"].iloc[0], color=NS_COLOR, linewidth=2, linestyle="--",
            label="Without market potential")
ax2.set_xscale("log")
ax2.set_xticks(sm["alpha"])
ax2.set_xticklabels([f"{a:g}" for a in sm["alpha"]])
ax2.minorticks_off()
ax2.set_xlabel("Distance decay α", fontsize=10)
ax2.set_ylabel("Median held-out R² (tons)", fontsize=10)
ax2.set_title("Out-of-sample accuracy", fontsize=11, color=TEXT_PRIMARY, loc="left")
_style_axes(ax2)
ax2.legend(fontsize=9, frameon=False, labelcolor=TEXT_PRIMARY, loc="center left", bbox_to_anchor=(0.02, 0.33))
title(fig, "Choosing α: broad market reach (small α) explains freight best")
fig.tight_layout(rect=(0, 0, 1, 0.92))
save(fig, "mp_six_alpha_scan.png")
print(sorted(p.name for p in OUT.glob("*.png")))
