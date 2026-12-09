from pathlib import Path
import re
import textwrap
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


def _hist(ax, values, xlabel):
    """Histogram of every state's value, zeros included."""
    values = np.asarray(values, dtype=float)
    ax.hist(values, bins=N_BINS, color=PLOT_COLOR, edgecolor="white", linewidth=1.5)
    _comma_format(ax.xaxis, values)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Number of states", fontsize=10)
    _style_axes(ax)


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _commodity_title(code, name):
    return "\n".join(textwrap.wrap(f"SCTG {code:02d}: {name}", 70))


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


def plot_PA_histograms(commodity_mapping, od_matrices):
    """Per commodity: side-by-side histograms of productions and attractions."""
    for code, name in commodity_mapping.items():
        P, A = productions_attractions(od_matrices[code])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, (values, short) in zip(axes, [(P, "Productions P"), (A, "Attractions A")]):
            _hist(ax, values, f"{short} (thousand tons, 2022)")
            ax.set_title(short, fontsize=11, color=TEXT_PRIMARY, loc="left")
        fig.suptitle(_commodity_title(code, name), fontsize=13, color=TEXT_PRIMARY, x=0.02, ha="left")
        fig.tight_layout()
        _save(fig, f"hist_PA_sctg{code:02d}_{_slug(name)[:40]}.png")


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
    Per commodity: P against each ln regressor in that commodity's production model (top row)
    and A against each ln(X_A) regressor (bottom row), matching the models' P = f(ln X) form.
    P and A stay in thousand tons, zeros included. The dashed line is a simple bivariate least-squares fit,
    shown only to judge linearity and spot outliers; it is not the multivariate model.
    """
    for code, name in commodity_mapping.items():
        P, A = productions_attractions(od_matrices[code])
        X_P_code = production_regressors(code, X_P)
        n_cols = max(X_P_code.shape[1], X_A.shape[1])
        fig, axes = plt.subplots(2, n_cols, figsize=(4.2 * n_cols, 8), squeeze=False)
        for row, (y, X, ylabel) in enumerate([(P, X_P_code, "Productions P (thousand tons)"), (A, X_A, "Attractions A (thousand tons)")]):
            for col_idx in range(n_cols):
                ax = axes[row, col_idx]
                if col_idx >= X.shape[1]:
                    ax.set_visible(False)
                    continue
                col = X.columns[col_idx]
                _scatter_with_fit(ax, np.log(X[col]), y, f"ln({VARIABLE_LABELS.get(col, col)})", ylabel)
        fig.suptitle(_commodity_title(code, name), fontsize=13, color=TEXT_PRIMARY, x=0.02, ha="left")
        fig.tight_layout()
        _save(fig, f"scatter_PA_sctg{code:02d}_{_slug(name)[:40]}.png")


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

    # same commodity subset as freight_forecast.main()
    commodity_codes = [1, 21, 28, 31, 32, 35]
    commodity_mapping = {code: code_to_commodity[code] for code in commodity_codes}

    generate_figures(commodity_mapping, od_matrices, X_P, X_A, real_income)


if __name__ == "__main__":
    main()
