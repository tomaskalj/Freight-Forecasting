"""2050 productions and attractions by commodity and scenario, as multiples of 2022. Repo figure style.
Run from repo root. argv[1] = scenario_totals.csv, argv[2] = output png."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from generate_figures import TEXT_PRIMARY, TEXT_SECONDARY, _style_axes

t = pd.read_csv(sys.argv[1])
ORDER = ["Base metals", "Paper articles", "Electronics", "Pharmaceuticals", "Nonmetal min. prods.",
         "Live animals/fish"]
SCEN = [("low", "Low", "#9dc8f7"), ("baseline", "Baseline", "#257de0"), ("high", "High", "#0e3d7e")]
base = t[t.year == 2022].set_index(["label", "commodity"])["tons"]
y50 = t[t.year == 2050].set_index(["label", "scenario", "commodity"])["tons"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
x = np.arange(len(ORDER))
w = 0.26
for ax, (lab, name) in zip(axes, [("P", "Productions"), ("A", "Attractions")]):
    for k, (sc, sc_name, color) in enumerate(SCEN):
        vals = np.array([y50[(lab, sc, c)] / base[(lab, c)] for c in ORDER])
        bars = ax.bar(x + (k - 1) * w, vals, w, color=color, edgecolor="white", linewidth=1, label=sc_name)
        for xi, v in zip(x + (k - 1) * w, vals):
            ax.text(xi, v + 0.06, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=TEXT_SECONDARY)
    ax.axhline(1, color="#888888", linewidth=1, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" min. prods.", "\nminerals").replace("Live animals/fish", "Live animals")
                        .replace(" articles", "") for c in ORDER], fontsize=9)
    total_base = base.xs(lab).sum()
    tot = {sc: sum(y50[(lab, sc, c)] for c in ORDER) / 1e6 for sc, _, _ in SCEN}
    ax.set_title(f"{name}: 2022 {total_base / 1e6:.2f} B tons → 2050 "
                 f"{tot['low']:.1f} / {tot['baseline']:.1f} / {tot['high']:.1f} B (low / baseline / high)",
                 fontsize=10.5, color=TEXT_PRIMARY, loc="left")
    _style_axes(ax)
axes[0].set_ylabel("2050 tons ÷ 2022 tons", fontsize=10)
axes[0].set_ylim(0, 6)
fig.legend(handles=[Patch(color=c, label=n) for _, n, c in SCEN] + [Line2D([], [], color="#888888", linestyle="--", label="2022 level")], loc="lower center", ncol=4, frameon=False,
           fontsize=10, labelcolor=TEXT_PRIMARY, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("2050 freight by commodity and economic scenario, relative to 2022", fontsize=13,
             color=TEXT_PRIMARY, x=0.01, y=0.99, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(sys.argv[2], dpi=150, bbox_inches="tight")
