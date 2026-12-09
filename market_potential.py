"""
Market potential: does access to markets in other states explain freight beyond a state's own economy?

    MP_i = sum_{j != i} Pop_j * d_ij^(-alpha)

d_ij is the great-circle distance in miles between 2020 Census centers of population (the same
centers get_distances.py uses), and Pop_j is the 2022 population. A larger alpha means only close
neighbors count.

For each commodity, ln(MP_i) is added to the generation model of freight_generation.py (same
regressors, PPML with HC1 standard errors), together with ln(land area). The land area control is
needed because small states (much of the Northeast) send more freight across borders simply because
their borders are close, and they also have high market potential.

Models are fit for
  - total flows and interstate flows (the OD matrix without its diagonal, i.e. without freight that
    stays in its state; about 65% of domestic tons stay in their state),
  - productions and attractions,
  - all 51 states and the 49 contiguous states (Alaska and Hawaii are far from everything and could
    drive the result on their own),
  - each alpha in ALPHAS,
for all 42 commodities.

Outputs go to market_potential/:
  scan.csv                     per flow type, target, sample and alpha: commodities with a significant
                               positive or negative MP effect, median MP elasticity, median deviance reduction
  by_commodity.csv             interstate attractions, contiguous states, REPORT_ALPHA: MP elasticity with
                               95% CI and p-value, pseudo R^2 and leave-one-state-out R^2 (in tons) with and
                               without MP
  residuals_mixed_freight.csv  same model for mixed freight (SCTG 43): ln(observed / predicted) per state,
                               with and without MP

Units: tons in thousand tons (as in FAF), distances in miles, land area in square miles.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from freight_generation import (
    CURR_DIR,
    construct_datasets,
    create_OD_matrices,
    load_census_data,
    load_employment_data,
    load_monetary_values,
    load_states_metadata,
    production_regressors,
    productions_attractions,
)
from get_distances import great_circle_distances, load_land_areas, load_population_centers


MP_DIR = CURR_DIR / "market_potential"
ALPHAS = [0.5, 1.0, 1.5, 2.0, 3.0]
REPORT_ALPHA = 0.5                  # best fit for interstate attractions in the scan
MIXED_FREIGHT = 43
SIGNIFICANCE = 0.05


def flows(od_matrix, interstate):
    """Productions and attractions; with interstate=True, freight that stays in its state is removed."""
    P, A = productions_attractions(od_matrix)
    if interstate:
        within = np.diag(od_matrix.to_numpy())
        P, A = P - within, A - within
    return P, A


def market_potential(distances, population, alpha):
    """MP_i = sum over other states j of Pop_j * d_ij^(-alpha); the state itself is excluded."""
    weights = distances.replace(0, np.nan) ** (-alpha)
    return (weights.fillna(0) @ population).rename("market_potential")


def fit_ppml(y, X):
    """PPML of y (tons) on ln(X), as in freight_generation.perform_poisson_regression."""
    return sm.GLM(y, sm.add_constant(np.log(X), has_constant="add"), family=sm.families.Poisson()).fit(cov_type="HC1")


def predict_ppml(res, X):
    return res.predict(sm.add_constant(np.log(X), has_constant="add"))


def pseudo_r2(y, fitted):
    """Squared correlation between observed and fitted tons (the repo's pseudo R^2)."""
    return np.corrcoef(y, fitted)[0, 1] ** 2


def loo_r2_tons(y, X):
    """Leave-one-state-out R^2 in tons: fit on the other states, predict the held-out one."""
    pred = pd.Series(np.nan, index=y.index)
    for state in y.index:
        train = y.index != state
        pred[state] = predict_ppml(fit_ppml(y[train], X[train]), X.loc[[state]]).iloc[0]
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


class MarketPotentialModel:
    """Generation models with and without market potential, on the repo's final specification."""

    def __init__(self):
        self.state_to_code, self.code_to_commodity = load_states_metadata()
        self.code_to_state = {code: state for state, code in self.state_to_code.items()}
        state_codes = list(self.state_to_code.values())

        E_prod = load_employment_data()
        gdp_income_df = load_monetary_values(self.state_to_code)
        census_2022_df = load_census_data(self.state_to_code)
        self.X_P, self.X_A, _ = construct_datasets(self.state_to_code, E_prod, gdp_income_df, census_2022_df)
        self.od_matrices = create_OD_matrices(self.state_to_code, self.code_to_commodity)

        self.land_area = load_land_areas(state_codes).rename("land_area")
        self.land_area.index = self.X_A.index
        self.distances = great_circle_distances(load_population_centers(state_codes))
        self.distances.index = self.distances.columns = self.X_A.index
        self.population = self.X_A["population"]

        self.samples = {
            "all 51": list(self.X_A.index),
            "contiguous 49": [s for s in self.X_A.index
                              if s not in (self.state_to_code["Alaska"], self.state_to_code["Hawaii"])],
        }

    def data(self, code, target, interstate, alpha, states):
        """y and X for one model; alpha=None leaves market potential out."""
        P, A = flows(self.od_matrices[code], interstate)
        y = P if target == "productions" else A
        X = production_regressors(code, self.X_P) if target == "productions" else self.X_A
        X = X.join(self.land_area)
        if alpha is not None:
            X = X.join(market_potential(self.distances, self.population, alpha))
        return y.loc[states], X.loc[states]

    def scan(self):
        rows = []
        for interstate in (False, True):
            for target in ("productions", "attractions"):
                for sample, states in self.samples.items():
                    base_deviance = {
                        code: fit_ppml(*self.data(code, target, interstate, None, states)).deviance
                        for code in self.code_to_commodity
                    }
                    for alpha in ALPHAS:
                        elasticity, p, deviance_reduction = [], [], []
                        for code in self.code_to_commodity:
                            res = fit_ppml(*self.data(code, target, interstate, alpha, states))
                            elasticity.append(res.params["market_potential"])
                            p.append(res.pvalues["market_potential"])
                            deviance_reduction.append(1 - res.deviance / base_deviance[code])
                        elasticity, p = np.array(elasticity), np.array(p)
                        rows.append({
                            "flows": "interstate" if interstate else "total",
                            "target": target,
                            "sample": sample,
                            "alpha": alpha,
                            "n_sig_positive": int(((p < SIGNIFICANCE) & (elasticity > 0)).sum()),
                            "n_sig_negative": int(((p < SIGNIFICANCE) & (elasticity < 0)).sum()),
                            "median_elasticity": np.median(elasticity),
                            "median_deviance_reduction": np.median(deviance_reduction),
                        })
        return pd.DataFrame(rows)

    def by_commodity(self, alpha=REPORT_ALPHA, target="attractions", interstate=True, sample="contiguous 49"):
        states = self.samples[sample]
        rows = []
        for code, name in self.code_to_commodity.items():
            y, X_base = self.data(code, target, interstate, None, states)
            _, X_mp = self.data(code, target, interstate, alpha, states)
            res_base, res_mp = fit_ppml(y, X_base), fit_ppml(y, X_mp)
            ci_low, ci_high = res_mp.conf_int().loc["market_potential"]
            rows.append({
                "sctg2": code,
                "commodity": name,
                "mp_elasticity": res_mp.params["market_potential"],
                "ci_low": ci_low,
                "ci_high": ci_high,
                "p": res_mp.pvalues["market_potential"],
                "pseudo_r2_without_mp": pseudo_r2(y, res_base.fittedvalues),
                "pseudo_r2_with_mp": pseudo_r2(y, res_mp.fittedvalues),
                "loo_r2_tons_without_mp": loo_r2_tons(y, X_base),
                "loo_r2_tons_with_mp": loo_r2_tons(y, X_mp),
            })
        return pd.DataFrame(rows).set_index("sctg2")

    def residuals(self, code, alpha=REPORT_ALPHA, target="attractions", interstate=True, sample="contiguous 49"):
        states = self.samples[sample]
        y, X_base = self.data(code, target, interstate, None, states)
        _, X_mp = self.data(code, target, interstate, alpha, states)
        out = pd.DataFrame({
            "log_ratio_without_mp": np.log(y / fit_ppml(y, X_base).fittedvalues),
            "log_ratio_with_mp": np.log(y / fit_ppml(y, X_mp).fittedvalues),
        })
        out.insert(0, "State", out.index.map(self.code_to_state))
        return out.reindex(out["log_ratio_without_mp"].abs().sort_values(ascending=False).index)


def main():
    model = MarketPotentialModel()
    MP_DIR.mkdir(exist_ok=True)

    scan = model.scan()
    scan.to_csv(MP_DIR / "scan.csv", index=False)
    print("Market potential scan (commodities out of 42 with a significant MP effect, PPML, HC1)")
    with pd.option_context("display.width", 160, "display.float_format", "{:,.3f}".format):
        print(scan.set_index(["flows", "target", "sample", "alpha"]))

    detail = model.by_commodity()
    detail.to_csv(MP_DIR / "by_commodity.csv")
    medians = detail.median(numeric_only=True)
    print(f"\nInterstate attractions, contiguous states, alpha={REPORT_ALPHA}: "
          f"{int(((detail.p < SIGNIFICANCE) & (detail.mp_elasticity > 0)).sum())} of {len(detail)} commodities "
          f"significant and positive; median leave-one-out R^2 in tons "
          f"{medians.loo_r2_tons_without_mp:.3f} without MP, {medians.loo_r2_tons_with_mp:.3f} with MP")

    residuals = model.residuals(MIXED_FREIGHT)
    residuals.to_csv(MP_DIR / "residuals_mixed_freight.csv")
    print("\nLargest mixed-freight residuals, ln(observed / predicted)")
    print(residuals.head(10).round(2).to_string(index=False))
    print(f"\nWrote scan.csv, by_commodity.csv and residuals_mixed_freight.csv to {MP_DIR}")


if __name__ == "__main__":
    main()
