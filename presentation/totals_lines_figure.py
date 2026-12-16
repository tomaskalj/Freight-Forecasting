"""Total domestic tons by year: one line per economic scenario (repo style, same data as totals_by_scenario.png).
Run from repo root. argv[1] = scenario_totals.csv, argv[2] = output png."""
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from freight_generation import BASE_YEAR, FORECAST_YEARS, load_states_metadata
from generate_figures import TEXT_SECONDARY, _comma_format, _grid_title, _panel_title, _style_axes, commodity_grid

CODES = [1, 21, 28, 31, 32, 35]
SCEN = [("high", "High", "#0e3d7e"), ("baseline", "Baseline", "#257de0"), ("low", "Low", "#9dc8f7")]
_, code_to_commodity = load_states_metadata()
mapping = {c: code_to_commodity[c] for c in CODES}
t = pd.read_csv(sys.argv[1])
P = t[t.label == "P"]
years = [BASE_YEAR] + FORECAST_YEARS

fig, axes = commodity_grid(mapping, panel_size=(4.2, 3.3))
for code, name in mapping.items():
    ax = axes[code]
    d = P[P.commodity == name]
    base = d[d.year == BASE_YEAR]["tons"].iloc[0]
    top = 0
    for s, label, color in SCEN:
        series = [base] + [d[(d.scenario == s) & (d.year == y)]["tons"].iloc[0] for y in FORECAST_YEARS]
        ax.plot(years, series, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                markeredgewidth=1.5, label=label)
        ax.text(years[-1] + 0.8, series[-1], label.lower(), fontsize=8, color=TEXT_SECONDARY, va="center")
        top = max(top, max(series))
    ax.set_ylim(bottom=0)
    ax.set_xlim(BASE_YEAR - 1.5, years[-1] + 5.5)
    ax.set_xticks(years)
    _comma_format(ax.yaxis, np.array([top]))
    ax.set_ylabel("Total tons (thousands)", fontsize=10)
    _style_axes(ax)
    _panel_title(ax, code, name)

handles = [Line2D([], [], color=c, linewidth=2, marker="o", label=l) for _, l, c in SCEN[::-1]]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
_grid_title(fig, "Total domestic tons by economic scenario")
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(sys.argv[2], dpi=150, bbox_inches="tight")
