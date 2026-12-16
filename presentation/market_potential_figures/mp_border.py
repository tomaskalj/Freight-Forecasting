"""
Border market potential: MP_i = sum of 2022 population of the states that share a land border with i
(rook adjacency: shared boundary > 1 km, so Four Corners point contacts don't count). Compared with the
distance-decay version (alpha = 0.5) on the same six-commodity spec. Run from repo root; argv[1] = out dir.
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from generate_figures import TEXT_PRIMARY, TEXT_SECONDARY
from generate_forecast_figures import STATE_EDGE, _map_axes, load_state_shapes
from get_distances import RAW_DIR
from market_potential import MarketPotentialModel, SIGNIFICANCE, fit_ppml, loo_r2_tons, market_potential

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
CODES = [1, 21, 28, 31, 32, 35]
m = MarketPotentialModel()
st = m.samples["contiguous 49"]
name = m.code_to_state

# ---- adjacency ----
shapes = gpd.read_file(f"zip://{RAW_DIR / 'cb_2023_us_state_500k.zip'}")
shapes["StateCode"] = shapes["STATEFP"].astype(int)
shapes = shapes[shapes["StateCode"].isin(st)].set_index("StateCode").to_crs("EPSG:5070")
boundary = shapes.geometry.boundary
neighbors = {i: [] for i in st}
for i in st:
    cand = shapes.index[shapes.geometry.intersects(shapes.geometry[i].buffer(100)) & (shapes.index != i)]
    for j in cand:
        if boundary[i].intersection(shapes.geometry[j].buffer(100)).length > 1000:
            neighbors[i].append(j)
pd.Series({name[i]: ", ".join(sorted(name[j] for j in n)) for i, n in neighbors.items()}).to_csv(OUT / "border_neighbors.csv")
print("neighbors:", {name[i]: len(n) for i, n in neighbors.items() if name[i] in
      ("New York", "Rhode Island", "Maine", "Michigan", "Tennessee", "Missouri", "California", "Washington DC")})

pop = m.population
border_mp = pd.Series({i: pop.loc[neighbors[i]].sum() for i in st}, name="market_potential")
dist_mp = market_potential(m.distances, pop, 0.5).loc[st]
print("corr ln(border MP), ln(MP a=0.5):", np.corrcoef(np.log(border_mp), np.log(dist_mp))[0, 1].round(2))
print("corr ln(border MP), ln(own pop):", np.corrcoef(np.log(border_mp), np.log(pop.loc[st]))[0, 1].round(2))

# ---- fit ----
rows = []
for code in CODES:
    y, X0 = m.data(code, "attractions", True, None, st)
    r0 = fit_ppml(y, X0)
    loo0 = loo_r2_tons(y, X0)
    for label, mp in [("distance-weighted, α = 0.5", dist_mp), ("bordering states only", border_mp)]:
        X1 = X0.join(mp.rename("market_potential"))
        r1 = fit_ppml(y, X1)
        lo, hi = r1.conf_int().loc["market_potential"]
        rows.append({"commodity": m.code_to_commodity[code], "version": label,
                     "elasticity": r1.params["market_potential"], "ci_low": lo, "ci_high": hi,
                     "p": r1.pvalues["market_potential"], "deviance_reduction": 1 - r1.deviance / r0.deviance,
                     "loo_without": loo0, "loo_with": loo_r2_tons(y, X1)})
d = pd.DataFrame(rows)
d.to_csv(OUT / "border_vs_distance.csv", index=False)
pd.set_option("display.width", 200)
print(d.round(3).to_string(index=False))
print(d.groupby("version").agg(n_sig=("p", lambda p: int(((p < SIGNIFICANCE) & (d.loc[p.index, "elasticity"] > 0)).sum())),
                               med_dev_red=("deviance_reduction", "median"), med_loo_without=("loo_without", "median"),
                               med_loo_with=("loo_with", "median")).round(3))

# ---- map ----
SEQ = mcolors.LinearSegmentedColormap.from_list("mp_blues", ["#eef5fd", "#b6d5f8", "#6aa9ee", "#2370cd", "#0e3d7e"])
codes = list(m.state_to_code.values())
states, _ = load_state_shapes(codes)
states = states.loc[st]
rel = border_mp / border_mp.median()
norm = mcolors.LogNorm(vmin=1 / 8, vmax=8)
fig, ax = plt.subplots(figsize=(10, 6))
states.join(rel.rename("value")).plot(column="value", ax=ax, cmap=SEQ, norm=norm, edgecolor=STATE_EDGE, linewidth=0.4)
_map_axes(ax)
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=norm), ax=ax, orientation="horizontal", fraction=0.04,
                  pad=0.02, shrink=0.55, extend="both")
cb.set_ticks([1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8])
cb.set_ticklabels(["÷8", "÷4", "÷2", "median", "×2", "×4", "×8"])
cb.ax.minorticks_off(); cb.ax.tick_params(colors=TEXT_SECONDARY, labelsize=9); cb.outline.set_visible(False)
cb.set_label("Population of bordering states, relative to the median state", fontsize=10, color=TEXT_PRIMARY)
fig.suptitle("Border market potential: population of the states that share a border",
             fontsize=13, color=TEXT_PRIMARY, x=0.01, y=0.995, ha="left")
fig.savefig(OUT / "map_market_potential_border.png", dpi=150, bbox_inches="tight")
print(rel.rename(index=name).sort_values().round(2).iloc[[0, 1, 2, -3, -2, -1]].to_dict())
