from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm


CURR_DIR = Path.cwd()
DATA_DIR = CURR_DIR / "data"
GENS_DIR = CURR_DIR / "generations"

# Independently draw from uniform distributions with following bounds
GDP_GROWTH_FACTORS = {
    "low": [1.00, 1.02],
    "baseline": [1.02, 1.04],
    "high": [1.04, 1.06]
}

# Scenario multipliers applied to the grown employment shares and population
SCENARIO_ADJUSTMENTS = {
    "low": {"emp_shares": 0.9, "population": 0.95},
    "baseline": {"emp_shares": 1.0, "population": 1.0},
    "high": {"emp_shares": 1.1, "population": 1.05},
}
EMP_SHARE_COLUMNS = ["emp_agriculture_share", "emp_goods_producing_share", "emp_manufacturing_share"]

FORECAST_YEARS = [2030, 2040, 2050]
BASE_YEAR = 2022
SEED = 42


def load_states_metadata():
    metadata = pd.read_excel(DATA_DIR / "state" / "FAF6_Metadata.xlsx", ["State", "Commodity (SCTG2)"])

    states = metadata["State"]
    # mapping between state names and their FIPS codes
    state_to_code = dict(zip(states["Description"], states["Numeric Label"]))

    commodities = metadata["Commodity (SCTG2)"]
    # mapping between commodity codes and their descriptions
    code_to_commodity = dict(zip(commodities["Numeric Label"], commodities["Description"]))
    
    return state_to_code, code_to_commodity


def load_employment_data(file_name="cbp22st"):
    cbp_df = pd.read_csv(DATA_DIR / f"{file_name}.txt", dtype={"fipstate": str, "naics": str})
    cbp_df = cbp_df[cbp_df["lfo"] == "-"]
    cbp_df["code"] = cbp_df["naics"].str.rstrip("/-")          # "311///" -> "311"
    emp_df = cbp_df.pivot_table(
        index="fipstate", columns="code", values="emp", aggfunc="sum"
    ).fillna(0).rename(
        columns={"": "emp_total"}
    )

    # codes come from: https://www2.census.gov/programs-surveys/cbp/technical-documentation/reference/naics-descriptions/naics2017.txt

    sector_map = {
        "emp_total": ["emp_total"],
        "emp_agriculture": ["11"],                # agriculture, forestry, fishing, and hunting
        "emp_goods_producing": ["21", "31"],      # goods-producing employment (manufacturing and mining, oil, and gas extraction)
        "emp_manufacturing": ["31"],              # manufacturing (31-33)
    }
    E_prod = pd.DataFrame({col: emp_df[codes].sum(axis=1) for col, codes in sector_map.items()})

    # E_shares = pd.DataFrame({
    #     "emp_agriculture_share": E_prod["emp_agriculture"] / E_prod["emp_total"],
    #     "emp_goods_producing_share": E_prod["emp_goods_producing"] / E_prod["emp_total"],
    #     "emp_manufacturing_share": E_prod["emp_manufacturing"] / E_prod["emp_total"]
    # })

    return E_prod


def get_employment_growth(years_since_2022):
    E_2021_prod = load_employment_data(file_name="cbp21st")
    E_2022_prod = load_employment_data(file_name="cbp22st")

    emp_share_growth_df = E_2022_prod / E_2021_prod
    emp_share_growth_df = emp_share_growth_df.replace(np.inf, 1.0001)

    future_emp_shares_df = emp_share_growth_df ** years_since_2022
    future_emp_shares_df = future_emp_shares_df.clip(0, 10)

    future_emp_df = future_emp_shares_df * E_2022_prod

    return future_emp_df


def load_monetary_values(state_to_code):
    gdp_income_df = pd.read_csv(
        DATA_DIR / "GDP_Income_Data.csv",
        usecols=["GeoFIPS", "GeoName", "Description", "2022"], 
        skiprows=[0, 1, 2, 212, 213, 214, 215, 216, 217]
    )
    gdp_income_df = gdp_income_df.dropna()
    gdp_income_df = gdp_income_df[gdp_income_df["GeoName"] != "United States"]
    gdp_income_df["GeoName"] = gdp_income_df["GeoName"].replace(
        "District of Columbia", "Washington DC"
    )
    gdp_income_df.insert(
        gdp_income_df.columns.get_loc("GeoName") + 1,
        "StateCode",
        gdp_income_df["GeoName"].map(state_to_code),
    )

    return gdp_income_df


def load_census_data(state_to_code):
    census_2022_df = pd.read_excel(
        DATA_DIR / "NST-EST2022-POP.xlsx",
        skiprows=[0, 1, 2, 3, 4, 5, 6, 7, 60, 61, 62, 63, 64, 65, 66]
    )
    census_2022_df.columns = ["State", "Base", "2020", "2021", "2022"]
    census_2022_df["State"] = census_2022_df["State"].str.lstrip(".")
    census_2022_df["State"] = census_2022_df["State"].replace(
        "District of Columbia", "Washington DC"
    )
    census_2022_df.insert(
        census_2022_df.columns.get_loc("State") + 1,
        "StateCode",
        census_2022_df["State"].map(state_to_code),
    )
    census_2022_df = census_2022_df.drop(["Base", "2020"], axis=1)
    # get a growth factor from 2021 to 2022: used to adjust predictor values in economic scenarios
    census_2022_df.insert(len(census_2022_df.columns), "Growth", census_2022_df["2022"] / census_2022_df["2021"])
    
    return census_2022_df


def construct_datasets(state_to_code, E_prod, gdp_income_df, census_2022_df):
    # Align everything on integer state codes, in the same order used for the OD matrices below
    state_index = pd.Index(list(state_to_code.values()), name="StateCode")
    E = E_prod.copy()
    E.index = E.index.astype(int)
    E = E.reindex(state_index)

    def gdp_income_series(keyword):
        rows = gdp_income_df[gdp_income_df["Description"].str.contains(keyword, regex=False)]
        return rows.set_index("StateCode")["2022"].astype(float).reindex(state_index)

    real_gdp = gdp_income_series("Real GDP")
    real_income = gdp_income_series("Real per capita personal income")
    population = census_2022_df.set_index("StateCode")["2022"].astype(float).reindex(state_index)

    X_P = pd.DataFrame({
        "emp_agriculture_share": E["emp_agriculture"] / E["emp_total"],
        "emp_goods_producing_share": E["emp_goods_producing"] / E["emp_total"],
        "real_gdp": real_gdp,
    }, index=state_index)

    X_A = pd.DataFrame({
        "population": population,
        "emp_manufacturing_share": E["emp_manufacturing"] / E["emp_total"],
    }, index=state_index)

    real_income = real_income.rename("real_per_capita_income")

    assert X_P.shape == (51, 3) and X_A.shape == (51, 2)
    assert not X_P.isna().any().any() and not X_A.isna().any().any() and not real_income.isna().any()

    # X_P holds every production candidate; production_regressors() picks the columns per commodity.
    # Real per capita income was dropped from the attraction model but is returned for plotting.
    return X_P, X_A, real_income


def draw_gdp_growth_paths(state_to_code, gdp_scenario, n_years, rng):
    """
    Cumulative real GDP growth factors relative to 2022, one row per state, one column per
    years_since_2022 (1..n_years). Each state's annual growth factor is drawn independently every
    year from U(GDP_GROWTH_FACTORS[gdp_scenario]). Taking all forecast years from one path keeps
    each state's GDP consistent over time (2035 builds on the same draws as 2030).
    """
    low, high = GDP_GROWTH_FACTORS[gdp_scenario]
    annual = rng.uniform(low, high, size=(len(state_to_code), n_years))
    return pd.DataFrame(
        annual.cumprod(axis=1),
        index=pd.Index(list(state_to_code.values()), name="StateCode"),
        columns=range(1, n_years + 1),
    )


def construct_future_datasets(years_since_2022, gdp_scenario, gdp_growth, state_to_code, gdp_income_df, census_2022_df):
    """
    X_P and X_A for the year 2022 + years_since_2022 under an economic scenario, built by growing
    the 2022 covariates:
      - employment: 2021->2022 growth per sector, compounded (get_employment_growth); the
        resulting shares are then scaled by SCENARIO_ADJUSTMENTS[gdp_scenario]["emp_shares"]
      - population: 2021->2022 growth, compounded, then scaled by
        SCENARIO_ADJUSTMENTS[gdp_scenario]["population"]
      - real GDP: 2022 value times gdp_growth, a cumulative growth factor per StateCode
    The future values are written into copies of the 2022 tables so construct_datasets
    computes the shares and aligns the states exactly as it does for the base year.
    """
    adjustments = SCENARIO_ADJUSTMENTS[gdp_scenario]
    future_emp_df = get_employment_growth(years_since_2022=years_since_2022)

    future_census_df = census_2022_df.copy()
    future_census_df["2022"] = (
        future_census_df["2022"] * future_census_df["Growth"] ** years_since_2022 * adjustments["population"]
    )

    future_gdp_income_df = gdp_income_df.copy()
    is_gdp = future_gdp_income_df["Description"].str.contains("Real GDP", regex=False)
    future_gdp_income_df.loc[is_gdp, "2022"] = (
        future_gdp_income_df.loc[is_gdp, "2022"].astype(float)
        * future_gdp_income_df.loc[is_gdp, "StateCode"].map(gdp_growth)
    )

    X_P_future, X_A_future, _ = construct_datasets(
        state_to_code, future_emp_df, future_gdp_income_df, future_census_df
    )
    for X in (X_P_future, X_A_future):
        share_cols = X.columns.intersection(EMP_SHARE_COLUMNS)
        X[share_cols] = X[share_cols] * adjustments["emp_shares"]

    return X_P_future, X_A_future


def create_OD_matrices(state_to_code, code_to_commodity):
    df = pd.read_csv(DATA_DIR / "state" / "FAF6.0_State.csv")

    # Filter to domestic flows (freight shipments moved from US domestic origins to US domestic destinations)
    df = df[df["trade_type"] == 1]

    state_codes = list(state_to_code.values())
    commodity_codes = list(code_to_commodity.keys())

    totals = (
        df.groupby(["sctg2", "dms_origst", "dms_destst"])["tons_2022"]
        .sum()
        .reindex(
            pd.MultiIndex.from_product(
                [commodity_codes, state_codes, state_codes],
                names=["sctg2", "dms_origst", "dms_destst"],
            ),
            fill_value=0,
        )
    )

    od_matrices = {
        code: totals.loc[code]
        .unstack("dms_destst")
        .reindex(index=state_codes, columns=state_codes)
        for code in commodity_codes
    }

    return od_matrices


def productions_attractions(od_matrix):
    """Row sums (productions P_i) and column sums (attractions A_j) of an OD matrix."""
    return od_matrix.sum(axis=1), od_matrix.sum(axis=0)


# Agricultural share only helps for agricultural commodities; every other commodity
# uses real GDP + manufacturing/mining share.
PRODUCTION_VARS_DEFAULT = ["emp_goods_producing_share", "real_gdp"]
PRODUCTION_VARS_BY_COMMODITY = {
    1: ["emp_agriculture_share", "emp_goods_producing_share", "real_gdp"],   # live animals/fish
}


def production_regressors(code, X_P):
    """The production-model columns of X_P for a given commodity."""
    return X_P[PRODUCTION_VARS_BY_COMMODITY.get(code, PRODUCTION_VARS_DEFAULT)]


def perform_regression(commodity_mapping, od_matrices, X_P, X_A):
    """Log-log OLS: P on ln(X_P regressors), A on ln(X_A regressors)."""
    results = {}

    for code in commodity_mapping.keys():
        P_i, A_j = productions_attractions(od_matrices[code])

        productions_res = sm.OLS(
            P_i, sm.add_constant(np.log(production_regressors(code, X_P)))
        ).fit()
        
        attractions_res = sm.OLS(
            A_j, sm.add_constant(np.log(X_A))
        ).fit()

        results[code] = {
            "productions_res": productions_res,
            "attractions_res": attractions_res
        }

    print("OLS (adjusted R^2, where predictors are log transformed)")
    for code, name in commodity_mapping.items():
        productions_res = results[code]["productions_res"]
        attractions_res = results[code]["attractions_res"]
        print(f"  {name}: Productions={productions_res.rsquared_adj:.3f}, Attractions={attractions_res.rsquared_adj:.3f}")

    return results


def _pseudo_r2(y, fitted):
    """Squared correlation between observed and fitted values, in tons."""
    return np.corrcoef(y, fitted)[0, 1] ** 2


def perform_poisson_regression(commodity_mapping, od_matrices, X_P, X_A):
    """
    Poisson pseudo-maximum likelihood (PPML): P (tons) = exp(b0 + b * ln X_P), same for A.
    Fitting in levels keeps tiny states such as DC from dominating the fit, and handles zeros.
    Tons are not counts, so standard errors are heteroskedasticity-robust (HC1).
    """
    results = {}

    for code in commodity_mapping.keys():
        P_i, A_j = productions_attractions(od_matrices[code])

        productions_res = sm.GLM(
            P_i, sm.add_constant(np.log(production_regressors(code, X_P))), family=sm.families.Poisson()
        ).fit(cov_type="HC1")

        attractions_res = sm.GLM(
            A_j, sm.add_constant(np.log(X_A)), family=sm.families.Poisson()
        ).fit(cov_type="HC1")

        results[code] = {
            "productions_res": productions_res,
            "attractions_res": attractions_res,
            "productions_pseudo_r2": _pseudo_r2(P_i, productions_res.fittedvalues),
            "attractions_pseudo_r2": _pseudo_r2(A_j, attractions_res.fittedvalues),
        }

    print("PPML (pseudo R^2 = squared corr(observed, fitted) in tons)")
    for code, name in commodity_mapping.items():
        r = results[code]
        print(f"  {name}: Productions={r['productions_pseudo_r2']:.3f}, Attractions={r['attractions_pseudo_r2']:.3f}")

    return results


def predict_poisson(ppml_results, commodity_mapping, X_P, X_A):
    """
    Productions and attractions (thousand tons) predicted by the fitted PPML models from
    covariates X_P and X_A. Returns two DataFrames: rows are states, columns are commodities.
    """
    productions, attractions = {}, {}
    for code, name in commodity_mapping.items():
        r = ppml_results[code]
        productions[name] = r["productions_res"].predict(
            sm.add_constant(np.log(production_regressors(code, X_P)), has_constant="add")
        )
        attractions[name] = r["attractions_res"].predict(
            sm.add_constant(np.log(X_A), has_constant="add")
        )
    return pd.DataFrame(productions), pd.DataFrame(attractions)


def forecast_productions_attractions(ppml_results, commodity_mapping, state_to_code, gdp_income_df,
                                     census_2022_df, years=FORECAST_YEARS, seed=SEED):
    """
    Forecast PPML productions and attractions for every state, economic scenario and year in years.
    Writes GENS_DIR/<scenario>/productions_<year>.csv and attractions_<year>.csv
    (rows: states, columns: commodities, values: thousand tons).
    """
    code_to_state = {code: state for state, code in state_to_code.items()}
    rng = np.random.default_rng(seed)
    n_years = max(years) - BASE_YEAR

    for scenario in GDP_GROWTH_FACTORS:
        gdp_paths = draw_gdp_growth_paths(state_to_code, scenario, n_years, rng)
        out_dir = GENS_DIR / scenario
        out_dir.mkdir(parents=True, exist_ok=True)

        for year in years:
            years_since_2022 = year - BASE_YEAR
            X_P_future, X_A_future = construct_future_datasets(
                years_since_2022, scenario, gdp_paths[years_since_2022], state_to_code, gdp_income_df, census_2022_df
            )
            productions, attractions = predict_poisson(ppml_results, commodity_mapping, X_P_future, X_A_future)

            for label, df in [("productions", productions), ("attractions", attractions)]:
                df.insert(0, "State", df.index.map(code_to_state))
                df.to_csv(out_dir / f"{label}_{year}.csv")

        print(f"Wrote {2 * len(years)} forecast files to {out_dir}")


def _loo_predictions(y, X, model):
    """
    Leave-one-out predictions: for each state, fit on the other 50 states and predict the held-out one.
    model is "ols" (P = b0 + b * ln X) or "ppml" (P = exp(b0 + b * ln X)).
    """
    # Log the regressors before adding the constant (log(1) = 0 would wipe it out), and build the
    # matrix once on all rows so the held-out row is predicted on the same log scale it was fit on.
    design = sm.add_constant(np.log(X))
    preds = pd.Series(np.nan, index=y.index)
    for state in y.index:
        train = y.index != state
        if model == "ols":
            res = sm.OLS(
                y[train], design.loc[train]
            ).fit()
        else:
            res = sm.GLM(
                y[train], design.loc[train], family=sm.families.Poisson()
            ).fit(cov_type="HC1")
        preds[state] = res.predict(design.loc[[state]]).iloc[0]
    return preds


def compare_loo(commodity_mapping, od_matrices, X_P, X_A):
    """
    Out-of-sample comparison of OLS and PPML by leave-one-state-out cross-validation.
    Metrics, all in thousand tons on held-out predictions:
      LOO R^2  1 - SSE / SST, can be negative if the model predicts worse than the mean
      RMSE     dominated by the largest states
      MAE      less sensitive to the largest states
      MdAPE    median absolute percentage error over states with nonzero tons; reflects typical states
      neg      number of negative predicted tons (only OLS can produce these)
    """
    rows = []
    for code, name in commodity_mapping.items():
        P_i, A_j = productions_attractions(od_matrices[code])
        for target, y, X in [("Productions", P_i, production_regressors(code, X_P)),
                             ("Attractions", A_j, X_A)]:
            for model in ("ols", "ppml"):
                pred = _loo_predictions(y, X, model)
                err = y - pred
                nonzero = y > 0
                rows.append({
                    "commodity": f"{code:02d} {name[:30]}",
                    "target": target,
                    "model": model.upper(),
                    "LOO R^2": 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                    "RMSE": np.sqrt((err ** 2).mean()),
                    "MAE": err.abs().mean(),
                    "MdAPE %": 100 * (err[nonzero].abs() / y[nonzero]).median(),
                    "neg": int((pred < 0).sum()),
                })

    table = pd.DataFrame(rows).set_index(["commodity", "target", "model"])
    with pd.option_context("display.float_format", "{:,.3f}".format, "display.width", 140):
        print("Leave-one-state-out comparison (lower RMSE / MAE / MdAPE is better; higher LOO R^2 is better)")
        print(table)
    return table


def main():
    state_to_code, code_to_commodity = load_states_metadata()
    E_prod = load_employment_data()
    gdp_income_df = load_monetary_values(state_to_code)
    census_2022_df = load_census_data(state_to_code)

    X_P, X_A, _ = construct_datasets(state_to_code, E_prod, gdp_income_df, census_2022_df)
    od_matrices = create_OD_matrices(state_to_code, code_to_commodity)

    # select a subset of commodities we want to do analysis on--these were randomly chosen
    commodity_codes_subset = [1, 21, 28, 31, 32, 35]
    commodity_names_subset = [code_to_commodity[code] for code in commodity_codes_subset]
    commodity_mapping = dict(zip(commodity_codes_subset, commodity_names_subset))

    perform_regression(commodity_mapping, od_matrices, X_P, X_A)
    print()
    ppml_results = perform_poisson_regression(commodity_mapping, od_matrices, X_P, X_A)
    print()
    forecast_productions_attractions(ppml_results, commodity_mapping, state_to_code, gdp_income_df, census_2022_df)

    # compare_loo(commodity_mapping, od_matrices, X_P, X_A)


if __name__ == "__main__":
    main()
