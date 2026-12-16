"""Market potential map for one alpha, repo style. Run from repo root: argv[1]=alpha, argv[2]=output png."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from freight_generation import load_census_data, load_states_metadata
from generate_figures import TEXT_PRIMARY, TEXT_SECONDARY
from generate_forecast_figures import STATE_EDGE, _map_axes, load_state_shapes
from get_distances import great_circle_distances, load_population_centers
from market_potential import market_potential

alpha = float(sys.argv[1])
SEQ = mcolors.LinearSegmentedColormap.from_list("mp_blues", ["#eef5fd", "#b6d5f8", "#6aa9ee", "#2370cd", "#0e3d7e"])
s2c, _ = load_states_metadata(); codes = list(s2c.values())
pop = load_census_data(s2c).set_index("StateCode")["2022"].astype(float).reindex(codes)
rel = market_potential(great_circle_distances(load_population_centers(codes)), pop, alpha)
rel = rel / rel.median()
print("range", rel.min().round(2), rel.max().round(2))
print(rel.rename(index={v: k for k, v in s2c.items()}).sort_values().round(2).iloc[[0, 1, 2, -3, -2, -1]].to_dict())
states, _ = load_state_shapes(codes)
norm = mcolors.LogNorm(vmin=1 / 3, vmax=3)
fig, ax = plt.subplots(figsize=(10, 6))
states.join(rel.rename("value")).plot(column="value", ax=ax, cmap=SEQ, norm=norm, edgecolor=STATE_EDGE, linewidth=0.4)
_map_axes(ax)
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=norm), ax=ax, orientation="horizontal", fraction=0.04,
                  pad=0.02, shrink=0.55, extend="both")
cb.set_ticks([1 / 3, 0.5, 1, 2, 3]); cb.set_ticklabels(["÷3", "÷2", "median", "×2", "×3"])
cb.ax.minorticks_off(); cb.ax.tick_params(colors=TEXT_SECONDARY, labelsize=9); cb.outline.set_visible(False)
cb.set_label(f"Market potential relative to the median state (α = {alpha:g})", fontsize=10, color=TEXT_PRIMARY)
fig.suptitle(f"Market potential, α = {alpha:g}: population of all other states, discounted by distance",
             fontsize=13, color=TEXT_PRIMARY, x=0.01, y=0.995, ha="left")
fig.savefig(sys.argv[2], dpi=150, bbox_inches="tight")
