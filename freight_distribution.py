"""
Doubly constrained gravity model for freight distribution (latex/out_dir/main.pdf).

    T_ijc = a_ic P_ic b_jc A_jc f_c(d_ij),    f_c(d) = d^(-alpha_c) exp(-beta_c d)

1. Calibration (2022). For each commodity, fit by PPML (Santos Silva and Tenreyro, 2006)
       T_ijc = exp(mu_ic + nu_jc - alpha_c log d_ij - beta_c d_ij)
   on the FAF6 domestic OD matrix, with origin fixed effects mu_ic and destination fixed effects nu_jc.
   Only alpha_c and beta_c are carried forward.

2. Forecast. For each economic scenario, year and commodity, take the forecast productions P_ic and
   attractions A_jc from freight_generation.py (generations/<scenario>/), scale the attractions so they
   sum to total productions (the production total is the control total), and run Furness balancing on
   the calibrated deterrence matrix f_c(d_ij) until every row sum is within TOLERANCE of P_ic and every
   column sum within TOLERANCE of A_jc.

Outputs go to distribution/: deterrence_parameters.csv and <scenario>/od_sctgXX_<year>.csv.

Units: tons in thousand tons (as in FAF), distances in miles (data/state_distances.csv, from get_distances.py).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from freight_generation import (
    CURR_DIR,
    DATA_DIR,
    FORECAST_YEARS,
    GDP_GROWTH_FACTORS,
    GENS_DIR,
    create_OD_matrices,
    load_states_metadata,
)


COMMODITY_CODES = [1, 21, 28, 31, 32, 35]       # same subset as freight_generation.main()
DISTANCES_PATH = DATA_DIR / "state_distances.csv"
DISTRIBUTION_DIR = CURR_DIR / "distribution"
TOLERANCE = 0.05                                # max relative error of row and column sums
MAX_ITERATIONS = 1000
DISTANCE_SCALE = 1000.0                         # fit on thousands of miles for better conditioning


def load_distances(state_codes):
    d = pd.read_csv(DISTANCES_PATH, index_col="StateCode")
    d.columns = d.columns.astype(int)
    d = d.loc[state_codes, state_codes]
    assert not d.isna().any().any() and (d.to_numpy() > 0).all()
    return d


def deterrence(d, alpha, beta):
    """f(d) = d^(-alpha) exp(-beta d), d in miles."""
    return d ** (-alpha) * np.exp(-beta * d)


def calibrate_deterrence(od_matrix, distances):
    """
    PPML with origin and destination fixed effects on one commodity's OD matrix.
    Origins with no outbound tons and destinations with no inbound tons are dropped, since their fixed
    effects would be -infinity. Returns alpha, beta (per mile), the fit and a pseudo R^2 in tons.
    """
    origins = od_matrix.index[od_matrix.sum(axis=1) > 0]
    destinations = od_matrix.columns[od_matrix.sum(axis=0) > 0]

    T = od_matrix.loc[origins, destinations].stack()
    T.index.names = ["origin", "destination"]
    d = distances.loc[origins, destinations].stack().reindex(T.index)

    o = T.index.get_level_values("origin")
    j = T.index.get_level_values("destination")
    X = pd.concat(
        [
            pd.get_dummies(o, prefix="o", drop_first=True, dtype=float),
            pd.get_dummies(j, prefix="d", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    X["log_d"] = np.log(d.to_numpy())
    X["d_scaled"] = d.to_numpy() / DISTANCE_SCALE
    X.index = T.index
    X = sm.add_constant(X)

    res = sm.GLM(T, X, family=sm.families.Poisson()).fit(cov_type="HC1", maxiter=200)
    alpha = -res.params["log_d"]
    beta = -res.params["d_scaled"] / DISTANCE_SCALE
    pseudo_r2 = np.corrcoef(T, res.fittedvalues)[0, 1] ** 2
    return alpha, beta, res, pseudo_r2


def furness(P, A, F, tol=TOLERANCE, max_iterations=MAX_ITERATIONS):
    """
    Doubly constrained balancing: find T_ij = a_i P_i b_j A_j F_ij with row sums P and column sums A.
    P and A must have equal totals. Alternates row and column scaling; stops once the largest relative
    error over all nonzero row and column targets is at most tol. Returns T, iterations and that error.
    """
    P, A, F = np.asarray(P, float), np.asarray(A, float), np.asarray(F, float)
    assert np.isclose(P.sum(), A.sum()), "productions and attractions must have equal totals"

    def max_relative_error(T):
        rows, cols = T.sum(axis=1), T.sum(axis=0)
        row_err = np.abs(rows[P > 0] / P[P > 0] - 1)
        col_err = np.abs(cols[A > 0] / A[A > 0] - 1)
        return max(row_err.max(initial=0), col_err.max(initial=0))

    T = F * np.outer(P, A)
    for iteration in range(1, max_iterations + 1):
        rows = T.sum(axis=1)
        T *= np.divide(P, rows, out=np.zeros_like(P), where=rows > 0)[:, None]
        cols = T.sum(axis=0)
        T *= np.divide(A, cols, out=np.zeros_like(A), where=cols > 0)[None, :]

        error = max_relative_error(T)
        if error <= tol:
            return T, iteration, error

    raise RuntimeError(f"Furness did not converge in {max_iterations} iterations (max relative error {error:.3%})")


def load_generations(scenario, year, code_to_commodity, state_codes):
    """Forecast productions and attractions (thousand tons) by StateCode, one column per commodity code."""
    out = []
    for label in ("productions", "attractions"):
        df = pd.read_csv(GENS_DIR / scenario / f"{label}_{year}.csv", index_col="StateCode")
        df = df[[code_to_commodity[code] for code in COMMODITY_CODES]]
        df.columns = COMMODITY_CODES
        out.append(df.loc[state_codes])
    return out


def main():
    state_to_code, code_to_commodity = load_states_metadata()
    state_codes = list(state_to_code.values())
    distances = load_distances(state_codes)
    od_matrices = create_OD_matrices(state_to_code, code_to_commodity)

    # 1. Calibrate the deterrence function on 2022 flows
    rows = []
    print("Deterrence calibration, 2022 FAF6 domestic flows (PPML with origin/destination fixed effects)")
    for code in COMMODITY_CODES:
        alpha, beta, res, pseudo_r2 = calibrate_deterrence(od_matrices[code], distances)
        se_alpha = res.bse["log_d"]
        se_beta = res.bse["d_scaled"] / DISTANCE_SCALE
        rows.append({
            "sctg2": code,
            "commodity": code_to_commodity[code],
            "alpha": alpha, "alpha_se": se_alpha,
            "beta_per_mile": beta, "beta_se": se_beta,
            "pseudo_r2": pseudo_r2,
        })
        print(f"  {code:02d} {code_to_commodity[code]:<22} alpha={alpha:7.3f} (se {se_alpha:.3f})  "
              f"beta={beta * 1000:7.3f} per 1000 mi (se {se_beta * 1000:.3f})  pseudo R^2={pseudo_r2:.3f}")

    params = pd.DataFrame(rows).set_index("sctg2")
    DISTRIBUTION_DIR.mkdir(exist_ok=True)
    params.to_csv(DISTRIBUTION_DIR / "deterrence_parameters.csv")

    # 2. Distribute forecast productions and attractions
    d = distances.to_numpy()
    print(f"\nFurness balancing (production totals as control totals, tolerance {TOLERANCE:.0%})")
    for scenario in GDP_GROWTH_FACTORS:
        out_dir = DISTRIBUTION_DIR / scenario
        out_dir.mkdir(parents=True, exist_ok=True)

        for year in FORECAST_YEARS:
            productions, attractions = load_generations(scenario, year, code_to_commodity, state_codes)

            for code in COMMODITY_CODES:
                P = productions[code].to_numpy()
                A = attractions[code].to_numpy()
                A_scaled = A * P.sum() / A.sum()
                F = deterrence(d, params.loc[code, "alpha"], params.loc[code, "beta_per_mile"])

                T, iterations, error = furness(P, A_scaled, F)

                od = pd.DataFrame(T, index=pd.Index(state_codes, name="origin"), columns=state_codes)
                od.to_csv(out_dir / f"od_sctg{code:02d}_{year}.csv")
                print(f"  {scenario:<8} {year} sctg{code:02d}: {iterations:3d} iterations, "
                      f"max error {error:.2%}, attractions scaled x{P.sum() / A.sum():.2f}")

        print(f"Wrote {len(FORECAST_YEARS) * len(COMMODITY_CODES)} OD matrices to {out_dir}")


if __name__ == "__main__":
    main()
