"""
Figures for the forecast results of freight_generation.py (generations/) and freight_distribution.py
(distribution/). Writes to figures/:

  map_production_growth_2050_baseline.png  production growth by state, 2022 -> 2050 (baseline), 2x3 maps
  map_flows_2050_baseline.png              largest interstate flows in 2050 (baseline), 2x3 maps
  deterrence_curves.png                    calibrated f_c(d) for every commodity
  tons_by_distance_band.png                share of tons by shipment distance: observed, fitted, 2050
  totals_by_scenario.png                   total tons 2022-2050, baseline with low-high range

Growth and distance comparisons use the models' fitted 2022 values as the base, so they show what the
forecast changes rather than mixing in the model's 2022 fit error.
"""
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from shapely import affinity
from shapely.geometry import box

from freight_distribution import COMMODITY_CODES, DISTRIBUTION_DIR, deterrence, furness, load_distances
from freight_generation import (
    BASE_YEAR,
    FORECAST_YEARS,
    GENS_DIR,
    construct_datasets,
    create_OD_matrices,
    load_census_data,
    load_employment_data,
    load_monetary_values,
    load_states_metadata,
    perform_poisson_regression,
    predict_poisson,
    productions_attractions,
)
from generate_figures import (
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _comma_format,
    _grid_title,
    _panel_title,
    _save,
    _style_axes,
    commodity_grid,
)
from get_distances import load_population_centers, RAW_DIR


SCENARIOS = ["low", "baseline", "high"]
MAP_YEAR = 2050
MAP_SCENARIO = "baseline"
TOP_FLOWS = 25
DETERRENCE_Y_MIN = 1e-6
GROWTH_COLOR_LIMIT = 3          # log2: growth map colors saturate at x8 and ÷8
DISTANCE_BANDS = [0, 250, 500, 1000, 2000, np.inf]
DISTANCE_BAND_LABELS = ["<250", "250–500", "500–1k", "1k–2k", "2k+"]

# Categorical slots in fixed order (reference palette, light mode)
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
FLOW_COLOR = "#1b64be"          # sequential blue step 550
STATE_FILL = "#efefef"          # neutral surface fill for base maps
STATE_EDGE = "#ffffff"
BAND_FILL = "#b6d5f8"           # sequential blue step 150

# Diverging ramp for growth ratios: red (decline) - gray midpoint - blue (growth)
DIVERGING = mcolors.LinearSegmentedColormap.from_list(
    "decline_growth",
    ["#8f1d1e", "#ec4647", "#f5b3b3", "#efefef", "#9dc8f7", "#2370cd", "#0e3d7e"],
)

ALBERS = "EPSG:5070"            # CONUS Albers equal-area


# ---------- map geometry ----------

def load_state_shapes(state_codes):
    """
    State polygons in Albers equal-area, with Alaska scaled down and Hawaii (main islands) moved into
    the empty space below the Southwest. Returns the GeoDataFrame and the per-state transform used,
    so points (population centers) can be moved the same way.
    """
    path = RAW_DIR / "cb_2023_us_state_500k.zip"
    states = gpd.read_file(f"zip://{path}")
    states["StateCode"] = states["STATEFP"].astype(int)
    states = states[states["StateCode"].isin(state_codes)].set_index("StateCode")

    # Drop Hawaii's northwestern islands, which would stretch the inset across the map
    hawaii_main = box(-161, 18, -154, 23)
    states.loc[[15], "geometry"] = states.loc[[15], "geometry"].intersection(hawaii_main)

    states = states.to_crs(ALBERS)

    transforms = {}
    for code, scale, anchor in [(2, 0.35, (-2.35e6, 0.15e6)), (15, 1.0, (-1.15e6, 0.25e6))]:
        geom = states.loc[code, "geometry"]
        origin = geom.centroid
        scaled = affinity.scale(geom, scale, scale, origin=origin)
        minx, miny, _, _ = scaled.bounds
        dx, dy = anchor[0] - minx, anchor[1] - miny
        states.loc[[code], "geometry"] = gpd.GeoSeries([affinity.translate(scaled, dx, dy)],
                                                       index=[code], crs=ALBERS)
        transforms[code] = (scale, origin, dx, dy)
    return states, transforms


def project_centers(centers, transforms):
    """Population centers (lat/lon) in the same map coordinates as load_state_shapes."""
    points = gpd.GeoSeries(gpd.points_from_xy(centers["LONGITUDE"], centers["LATITUDE"]),
                           index=centers.index, crs="EPSG:4326").to_crs(ALBERS)
    for code, (scale, origin, dx, dy) in transforms.items():
        moved = affinity.translate(affinity.scale(points[code], scale, scale, origin=origin), dx, dy)
        points[code] = moved
    return pd.DataFrame({"x": points.x, "y": points.y})


def _map_axes(ax):
    ax.set_axis_off()
    ax.set_aspect("equal")


# ---------- data ----------

def load_generation(label, scenario, year, code_to_commodity, state_codes):
    df = pd.read_csv(GENS_DIR / scenario / f"{label}_{year}.csv", index_col="StateCode")
    df = df[[code_to_commodity[c] for c in COMMODITY_CODES]]
    df.columns = COMMODITY_CODES
    return df.loc[state_codes]


def load_od(scenario, year, code, state_codes):
    od = pd.read_csv(DISTRIBUTION_DIR / scenario / f"od_sctg{code:02d}_{year}.csv", index_col="origin")
    od.columns = od.columns.astype(int)
    return od.loc[state_codes, state_codes]


def fitted_2022_productions(state_to_code, commodity_mapping):
    """Generation-model productions at 2022 covariates, by StateCode and commodity code."""
    E_prod = load_employment_data()
    gdp_income_df = load_monetary_values(state_to_code)
    census_2022_df = load_census_data(state_to_code)
    od_matrices = create_OD_matrices(state_to_code, {c: n for c, n in commodity_mapping.items()})
    X_P, X_A, _ = construct_datasets(state_to_code, E_prod, gdp_income_df, census_2022_df)
    results = perform_poisson_regression(commodity_mapping, od_matrices, X_P, X_A)
    productions, _ = predict_poisson(results, commodity_mapping, X_P, X_A)
    productions.columns = list(commodity_mapping)
    return productions


# ---------- figures ----------

def plot_production_growth_map(states, growth, commodity_mapping):
    """Choropleth of 2050 baseline / fitted 2022 productions, log-scaled diverging colors around 1."""
    # Colors saturate at x8 / ÷8 so a few extreme states don't wash out the rest
    log_growth = np.log2(growth)
    limit = GROWTH_COLOR_LIMIT
    norm = mcolors.Normalize(vmin=-limit, vmax=limit)

    fig, axes = commodity_grid(commodity_mapping, panel_size=(4.6, 3.2))
    for code, name in commodity_mapping.items():
        ax = axes[code]
        gdf = states.assign(value=log_growth[code])
        gdf.plot(column="value", ax=ax, cmap=DIVERGING, norm=norm, edgecolor=STATE_EDGE, linewidth=0.4)
        _map_axes(ax)
        _panel_title(ax, code, name)

    _grid_title(fig, f"Growth in productions by state, 2022 to {MAP_YEAR} ({MAP_SCENARIO} scenario)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    cax = fig.add_axes((0.3, 0.05, 0.4, 0.02))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both")
    ticks = np.arange(-limit, limit + 1)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"÷{2 ** -t:g}" if t < 0 else f"×{2 ** t:g}" for t in ticks])
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    cbar.set_label(f"{MAP_YEAR} productions ÷ model's 2022 productions (red: decline, blue: growth)",
                   fontsize=10, color=TEXT_PRIMARY)
    _save(fig, f"map_production_growth_{MAP_YEAR}_{MAP_SCENARIO}.png")


def plot_flow_map(states, points, od_by_code, commodity_mapping, code_to_state):
    """Top interstate flows as curved arrows between population centers; width scales with tons."""
    fig, axes = commodity_grid(commodity_mapping, panel_size=(4.6, 3.2))
    for code, name in commodity_mapping.items():
        ax = axes[code]
        states.plot(ax=ax, color=STATE_FILL, edgecolor=STATE_EDGE, linewidth=0.4)

        flows = od_by_code[code].stack()
        flows.index.names = ["origin", "destination"]
        flows = flows[flows.index.get_level_values(0) != flows.index.get_level_values(1)]
        top = flows.nlargest(TOP_FLOWS)
        max_tons = top.iloc[0]

        # Draw small flows first so the largest sit on top
        for (o, d), tons in top.iloc[::-1].items():
            width = 0.4 + 3.6 * tons / max_tons
            arrow = FancyArrowPatch(
                (points.loc[o, "x"], points.loc[o, "y"]), (points.loc[d, "x"], points.loc[d, "y"]),
                connectionstyle="arc3,rad=0.25", arrowstyle="-|>", mutation_scale=4 + 4 * tons / max_tons,
                linewidth=width, color=FLOW_COLOR, alpha=0.75, shrinkA=0, shrinkB=2,
            )
            ax.add_patch(arrow)
        _map_axes(ax)
        _panel_title(ax, code, name)

        o, d = top.index[0]
        ax.text(0.0, 0.0, f"Widest: {code_to_state[o]} → {code_to_state[d]}, {max_tons:,.0f} thousand tons",
                transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY, va="top")

    _grid_title(fig, f"Largest {TOP_FLOWS} interstate flows, {MAP_YEAR} ({MAP_SCENARIO} scenario); "
                     "line width ∝ tons within each map; within-state flows not shown")
    fig.tight_layout(h_pad=2.5)
    _save(fig, f"map_flows_{MAP_YEAR}_{MAP_SCENARIO}.png")


def plot_deterrence_curves(params, commodity_mapping):
    """f_c(d) / f_c(100 mi) on a log scale; marks the minimum where beta_c < 0."""
    d = np.linspace(50, 5000, 400)
    fig, ax = plt.subplots(figsize=(10, 5))
    for color, (code, name) in zip(SERIES_COLORS, commodity_mapping.items()):
        alpha, beta = params.loc[code, "alpha"], params.loc[code, "beta_per_mile"]
        f = deterrence(d, alpha, beta) / deterrence(100.0, alpha, beta)
        ax.plot(d, f, color=color, linewidth=2, label=f"SCTG {code:02d}: {name}")
        if beta < 0:
            d_star = alpha / -beta
            if d_star <= d.max():
                f_star = deterrence(d_star, alpha, beta) / deterrence(100.0, alpha, beta)
                ax.plot(d_star, f_star, "o", color=color, markersize=8, markeredgecolor="white",
                        markeredgewidth=2, zorder=4)
                # label above the point, except far out where the rising electronics curve passes above
                above = d_star < 3000
                ax.annotate(f"minimum at {d_star:,.0f} mi", (d_star, f_star), xytext=(0, 12 if above else -12),
                            ha="center", va="bottom" if above else "top",
                            textcoords="offset points", fontsize=9, color=TEXT_SECONDARY)

    ax.set_yscale("log")
    ax.set_ylim(DETERRENCE_Y_MIN, 10)    # live animals/fish keeps falling below the plot
    ax.set_xlim(0, d.max())
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Distance d (miles)", fontsize=10)
    ax.set_ylabel("Deterrence f(d), relative to f(100 mi)", fontsize=10)
    _style_axes(ax)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.legend(fontsize=9, frameon=False, labelcolor=TEXT_PRIMARY, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle("Calibrated deterrence functions, f(d) = d^(−α) exp(−βd)", fontsize=13,
                 color=TEXT_PRIMARY, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, "deterrence_curves.png")


def _band_shares(od, distances):
    bands = pd.cut(distances.to_numpy().ravel(), DISTANCE_BANDS, right=False, labels=DISTANCE_BAND_LABELS)
    tons = pd.Series(od.to_numpy().ravel()).groupby(bands, observed=False).sum()
    return 100 * tons / tons.sum()


def plot_distance_bands(observed, fitted, forecast, distances, commodity_mapping):
    """Grouped bars: % of tons per distance band, observed 2022 vs fitted 2022 vs 2050 baseline."""
    series = [("Observed 2022 (FAF6)", observed), ("Model, 2022", fitted),
              (f"Model, {MAP_YEAR} {MAP_SCENARIO}", forecast)]
    x = np.arange(len(DISTANCE_BAND_LABELS))
    width = 0.27

    fig, axes = commodity_grid(commodity_mapping, panel_size=(4.4, 3.4))
    for code, name in commodity_mapping.items():
        ax = axes[code]
        for k, (label, ods) in enumerate(series):
            shares = _band_shares(ods[code], distances)
            ax.bar(x + (k - 1) * width, shares.to_numpy(), width, color=SERIES_COLORS[k],
                   edgecolor="white", linewidth=1, label=label)
        ax.set_xticks(x, DISTANCE_BAND_LABELS, fontsize=8)
        ax.set_xlabel("Shipment distance (miles)", fontsize=10)
        ax.set_ylabel("Share of tons (%)", fontsize=10)
        _style_axes(ax)
        _panel_title(ax, code, name)

    handles = [Patch(color=SERIES_COLORS[k], label=label) for k, (label, _) in enumerate(series)]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    _grid_title(fig, "Share of tons by shipment distance (within-state flows use the intrazonal distance)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "tons_by_distance_band.png")


def plot_totals_by_scenario(totals_2022, totals, commodity_mapping):
    """Total tons by year: baseline line with the low-high range shaded."""
    years = [BASE_YEAR] + FORECAST_YEARS
    fig, axes = commodity_grid(commodity_mapping, panel_size=(4.2, 3.3))
    for code, name in commodity_mapping.items():
        ax = axes[code]
        series = {s: [totals_2022[code]] + [totals[(s, y)][code] for y in FORECAST_YEARS] for s in SCENARIOS}
        ax.fill_between(years, series["low"], series["high"], color=BAND_FILL, linewidth=0, label="Low–high range")
        ax.plot(years, series["baseline"], color=SERIES_COLORS[0], linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label="Baseline")
        for s, va in [("high", "bottom"), ("low", "top")]:
            ax.text(years[-1], series[s][-1], f" {s}", fontsize=8, color=TEXT_SECONDARY, va=va)
        ax.set_ylim(bottom=0)
        ax.set_xticks(years)
        _comma_format(ax.yaxis, np.array(series["high"]))
        ax.set_ylabel("Total tons (thousands)", fontsize=10)
        _style_axes(ax)
        _panel_title(ax, code, name)

    handles = [Line2D([], [], color=SERIES_COLORS[0], linewidth=2, marker="o", label="Baseline"),
               Patch(color=BAND_FILL, label="Low–high range")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10)
    _grid_title(fig, "Total domestic tons by economic scenario")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "totals_by_scenario.png")


def main():
    state_to_code, code_to_commodity = load_states_metadata()
    code_to_state = {c: s for s, c in state_to_code.items()}
    state_codes = list(state_to_code.values())
    commodity_mapping = {c: code_to_commodity[c] for c in COMMODITY_CODES}

    distances = load_distances(state_codes)
    params = pd.read_csv(DISTRIBUTION_DIR / "deterrence_parameters.csv", index_col="sctg2")
    od_2022 = create_OD_matrices(state_to_code, code_to_commodity)

    # Model's 2022 OD: Furness with observed P and A and the calibrated deterrence reproduces the PPML fit
    fitted_od, observed_od = {}, {}
    for code in COMMODITY_CODES:
        P, A = productions_attractions(od_2022[code])
        F = deterrence(distances.to_numpy(), params.loc[code, "alpha"], params.loc[code, "beta_per_mile"])
        T, _, _ = furness(P.to_numpy(), A.to_numpy(), F, tol=1e-4, max_iterations=20000)
        fitted_od[code] = pd.DataFrame(T, index=state_codes, columns=state_codes)
        observed_od[code] = od_2022[code]

    forecast_od = {c: load_od(MAP_SCENARIO, MAP_YEAR, c, state_codes) for c in COMMODITY_CODES}

    totals_2022 = {c: od_2022[c].to_numpy().sum() for c in COMMODITY_CODES}
    totals = {(s, y): load_generation("productions", s, y, code_to_commodity, state_codes).sum()
              for s in SCENARIOS for y in FORECAST_YEARS}

    fitted_P_2022 = fitted_2022_productions(state_to_code, commodity_mapping)
    P_future = load_generation("productions", MAP_SCENARIO, MAP_YEAR, code_to_commodity, state_codes)
    growth = P_future / fitted_P_2022.loc[state_codes]

    states, transforms = load_state_shapes(state_codes)
    points = project_centers(load_population_centers(state_codes), transforms)

    plot_production_growth_map(states, growth, commodity_mapping)
    plot_flow_map(states, points, forecast_od, commodity_mapping, code_to_state)
    plot_deterrence_curves(params, commodity_mapping)
    plot_distance_bands(observed_od, fitted_od, forecast_od, distances, commodity_mapping)
    plot_totals_by_scenario(totals_2022, totals, commodity_mapping)


if __name__ == "__main__":
    main()
