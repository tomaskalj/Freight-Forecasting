from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from freight_generation import (
    construct_datasets,
    create_OD_matrices,
    load_census_data,
    load_employment_data,
    load_monetary_values,
    load_states_metadata,
    production_regressors,
    productions_attractions,
)


FIGURES_DIR = Path.cwd() / "figures"

PLOT_COLOR     = "#257de0"   # single-series mark color
FIT_COLOR      = "#666666"   # reference fit line (secondary text gray)
TEXT_PRIMARY   = "#191919"
TEXT_SECONDARY = "#666666"
N_BINS         = 12          # ~sqrt(51) states; more bins makes the histogram sparse

VARIABLE_LABELS = {
    "real_gdp": "Real GDP (millions of chained 2017 $)",
    "real_per_capita_income": "Real per capita personal income (constant 2017 $)",
    "population": "Population (2022)",
    "emp_agriculture_share": "Agriculture employment share",
    "emp_manufacturing_mining_share": "Manufacturing + mining employment share",
    "emp_manufacturing_share": "Manufacturing employment share",
}


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT_PRIMARY)
    ax.yaxis.label.set_color(TEXT_PRIMARY)


def _comma_format(axis, values):
    """Show 3,000,000 rather than a "1e6" axis offset for large-valued axes."""
    if np.max(np.abs(values)) >= 1000:
        axis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        axis.set_major_locator(matplotlib.ticker.MaxNLocator(5))   # comma labels are wide; avoid collisions


def _hist(ax, values, xlabel):
    """Histogram of every state's value, zeros included."""
    values = np.asarray(values, dtype=float)
    ax.hist(values, bins=N_BINS, color=PLOT_COLOR, edgecolor="white", linewidth=1.5)
    _comma_format(ax.xaxis, values)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Number of states", fontsize=10)
    _style_axes(ax)


def _save(fig, filename):
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_raw_log_histogram(values, label, filename, title=None):
    """One figure with two panels: the raw distribution and the natural-log distribution."""
    values = pd.Series(values).astype(float)
    fig, (ax_raw, ax_log) = plt.subplots(1, 2, figsize=(10, 4))
    _hist(ax_raw, values, label)
    _hist(ax_log, np.log(values), f"ln({label})")
    ax_raw.set_title("Raw", fontsize=11, color=TEXT_PRIMARY, loc="left")
    ax_log.set_title("Log", fontsize=11, color=TEXT_PRIMARY, loc="left")
    fig.suptitle(title or label, fontsize=13, color=TEXT_PRIMARY, x=0.02, ha="left")
    fig.tight_layout()
    _save(fig, filename)


def plot_regressor_histograms(X_P, X_A, extra=None):
    """
    Raw + log histograms for every independent variable in X_P, X_A and any extra columns.
    The models use ln(regressor), so the log panel shows the distribution the fit actually sees.
    """
    regressors = pd.concat([X_P, X_A] + ([extra] if extra is not None else []), axis=1)
    regressors = regressors.loc[:, ~regressors.columns.duplicated()]
    for col in regressors.columns:
        label = VARIABLE_LABELS.get(col, col)
        plot_raw_log_histogram(regressors[col], label, f"hist_{col}.png", title=label)


def commodity_grid(commodity_mapping, panel_size=(4.2, 3.6), **kwargs):
    """A 2x3 grid of axes, one per commodity, in commodity_mapping order. Returns fig and {code: ax}."""
    n_rows, n_cols = 2, 3
    assert len(commodity_mapping) <= n_rows * n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(panel_size[0] * n_cols, panel_size[1] * n_rows), **kwargs)
    axes = axes.ravel()
    for ax in axes[len(commodity_mapping):]:
        ax.set_visible(False)
    return fig, dict(zip(commodity_mapping, axes))


def _panel_title(ax, code, name):
    ax.set_title(f"SCTG {code:02d}: {name}", fontsize=11, color=TEXT_PRIMARY, loc="left")


def _grid_title(fig, title):
    fig.suptitle(title, fontsize=13, color=TEXT_PRIMARY, x=0.01, ha="left")


def plot_PA_histograms(commodity_mapping, od_matrices):
    """Histograms of 2022 productions and of 2022 attractions: one 2x3 figure each, a panel per commodity."""
    for i, (short, filename) in enumerate([("Productions P", "hist_productions_by_commodity.png"),
                                           ("Attractions A", "hist_attractions_by_commodity.png")]):
        fig, axes = commodity_grid(commodity_mapping)
        for code, name in commodity_mapping.items():
            values = productions_attractions(od_matrices[code])[i]
            _hist(axes[code], values, f"{short} (thousand tons)")
            _panel_title(axes[code], code, name)
        _grid_title(fig, f"{short.split()[0]} by state, 2022")
        fig.tight_layout()
        _save(fig, filename)


def _scatter_with_fit(ax, x, y, xlabel, ylabel):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ax.scatter(x, y, s=28, color=PLOT_COLOR, edgecolor="white", linewidth=0.8, zorder=3)
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, intercept + slope * xs, color=FIT_COLOR, linewidth=2, linestyle="--", zorder=2)
    r = np.corrcoef(x, y)[0, 1]
    ax.text(0.03, 0.95, f"slope = {slope:.3g}, r = {r:.2f}", transform=ax.transAxes,
            fontsize=9, color=TEXT_SECONDARY, va="top")
    _comma_format(ax.xaxis, x)
    _comma_format(ax.yaxis, y)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    _style_axes(ax)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)


def plot_PA_scatters(commodity_mapping, od_matrices, X_P, X_A):
    """
    One 2x3 figure per (target, regressor): P against each ln production regressor, and A against each
    ln(X_A) regressor, a panel per commodity, matching the models' P = f(ln X) form. P and A stay in
    thousand tons, zeros included. The dashed line is a simple bivariate least-squares fit, shown only to
    judge linearity and spot outliers; it is not the multivariate model. Panels for commodities whose
    production model leaves the regressor out are marked "not in model".
    """
    production_vars = list(dict.fromkeys(
        col for code in commodity_mapping for col in production_regressors(code, X_P).columns
    ))
    targets = [("P", "Productions P (thousand tons)", X_P, production_vars),
               ("A", "Attractions A (thousand tons)", X_A, list(X_A.columns))]

    for target, ylabel, X, columns in targets:
        for col in columns:
            label = VARIABLE_LABELS.get(col, col)
            fig, axes = commodity_grid(commodity_mapping)
            for code, name in commodity_mapping.items():
                P, A = productions_attractions(od_matrices[code])
                y = P if target == "P" else A
                ax = axes[code]
                _scatter_with_fit(ax, np.log(X[col]), y, f"ln({label})", ylabel)
                _panel_title(ax, code, name)
                if target == "P" and col not in production_regressors(code, X_P).columns:
                    ax.text(0.97, 0.95, "not in model", transform=ax.transAxes, fontsize=9,
                            color=TEXT_SECONDARY, va="top", ha="right")
            _grid_title(fig, f"{ylabel.split(' (')[0]} vs ln({label}), 2022")
            fig.tight_layout()
            _save(fig, f"scatter_{target}_{col}.png")


def generate_figures(commodity_mapping, od_matrices, X_P, X_A, real_income):
    # real per capita income is no longer an attraction regressor but its histogram is kept
    plot_regressor_histograms(X_P, X_A, extra=real_income.to_frame())
    plot_PA_histograms(commodity_mapping, od_matrices)
    plot_PA_scatters(commodity_mapping, od_matrices, X_P, X_A)


def main():
    state_to_code, code_to_commodity = load_states_metadata()
    E_prod = load_employment_data()
    gdp_income_df = load_monetary_values(state_to_code)
    census_2022_df = load_census_data(state_to_code)

    X_P, X_A, real_income = construct_datasets(state_to_code, E_prod, gdp_income_df, census_2022_df)
    od_matrices = create_OD_matrices(state_to_code, code_to_commodity)

    # same commodity subset as freight_generation.main()
    commodity_codes = [1, 21, 28, 31, 32, 35]
    commodity_mapping = {code: code_to_commodity[code] for code in commodity_codes}

    generate_figures(commodity_mapping, od_matrices, X_P, X_A, real_income)


if __name__ == "__main__":
    main()
