"""Share of tons by shipment distance, observed 2022 (FAF6) vs the model's 2022 distribution. Repo style;
the model's 2022 OD is built exactly as in generate_forecast_figures.main(). Run from repo root; argv[1] = output png."""
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from freight_distribution import COMMODITY_CODES, DISTRIBUTION_DIR, deterrence, furness, load_distances
from freight_generation import create_OD_matrices, load_states_metadata, productions_attractions
from generate_figures import TEXT_SECONDARY, _grid_title, _panel_title, _style_axes, commodity_grid
from generate_forecast_figures import DISTANCE_BAND_LABELS, SERIES_COLORS, _band_shares

state_to_code, code_to_commodity = load_states_metadata()
state_codes = list(state_to_code.values())
mapping = {c: code_to_commodity[c] for c in COMMODITY_CODES}
distances = load_distances(state_codes)
params = pd.read_csv(DISTRIBUTION_DIR / "deterrence_parameters.csv", index_col="sctg2")
od_2022 = create_OD_matrices(state_to_code, code_to_commodity)

x = np.arange(len(DISTANCE_BAND_LABELS))
width = 0.38
fig, axes = commodity_grid(mapping, panel_size=(4.4, 3.4))
for code, name in mapping.items():
    P, A = productions_attractions(od_2022[code])
    F = deterrence(distances.to_numpy(), params.loc[code, "alpha"], params.loc[code, "beta_per_mile"])
    T, _, _ = furness(P.to_numpy(), A.to_numpy(), F, tol=1e-4, max_iterations=20000)
    observed = _band_shares(od_2022[code], distances)
    fitted = _band_shares(pd.DataFrame(T, index=state_codes, columns=state_codes), distances)
    ax = axes[code]
    for k, (label, shares) in enumerate([("Observed 2022 (FAF6)", observed), ("Model, 2022", fitted)]):
        ax.bar(x + (k - 0.5) * width, shares.to_numpy(), width, color=SERIES_COLORS[k], edgecolor="white",
               linewidth=1, label=label)
    gap = 0.5 * np.abs(observed - fitted).sum()
    ax.text(0.98, 0.95, f"{gap:.1f}% of tons in a different band", transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color=TEXT_SECONDARY)
    ax.set_xticks(x, DISTANCE_BAND_LABELS, fontsize=8)
    ax.set_xlabel("Shipment distance (miles)", fontsize=10)
    ax.set_ylabel("Share of tons (%)", fontsize=10)
    _style_axes(ax)
    _panel_title(ax, code, name)
    print(f"{name}: {gap:.1f}%")

handles = [Patch(color=SERIES_COLORS[k], label=l) for k, l in enumerate(["Observed 2022 (FAF6)", "Model, 2022"])]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10)
_grid_title(fig, "Share of tons by shipment distance, 2022: observed vs model "
                 "(within-state flows use the intrazonal distance)")
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(sys.argv[1], dpi=150, bbox_inches="tight")
