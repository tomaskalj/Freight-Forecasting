"""Market potential for the six study commodities only, at every alpha. Run from repo root; argv[1] = out dir."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from market_potential import MarketPotentialModel, SIGNIFICANCE, fit_ppml, loo_r2_tons, pseudo_r2

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
CODES = [1, 21, 28, 31, 32, 35]
ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
m = MarketPotentialModel()
states = m.samples["contiguous 49"]
rows = []
for code in CODES:
    y, X0 = m.data(code, "attractions", True, None, states)
    r0 = fit_ppml(y, X0)
    loo0 = loo_r2_tons(y, X0)
    for alpha in ALPHAS:
        _, X1 = m.data(code, "attractions", True, alpha, states)
        r1 = fit_ppml(y, X1)
        lo, hi = r1.conf_int().loc["market_potential"]
        rows.append({"sctg2": code, "commodity": m.code_to_commodity[code], "alpha": alpha,
                     "mp_elasticity": r1.params["market_potential"], "ci_low": lo, "ci_high": hi,
                     "p": r1.pvalues["market_potential"],
                     "deviance_reduction": 1 - r1.deviance / r0.deviance,
                     "pseudo_r2_without_mp": pseudo_r2(y, r0.fittedvalues),
                     "pseudo_r2_with_mp": pseudo_r2(y, r1.fittedvalues),
                     "loo_r2_tons_without_mp": loo0, "loo_r2_tons_with_mp": loo_r2_tons(y, X1)})
d = pd.DataFrame(rows)
d.to_csv(OUT / "six_by_alpha.csv", index=False)
summ = d.groupby("alpha").agg(n_sig_pos=("p", lambda p: int(((p < SIGNIFICANCE) & (d.loc[p.index, "mp_elasticity"] > 0)).sum())),
                              n_sig_neg=("p", lambda p: int(((p < SIGNIFICANCE) & (d.loc[p.index, "mp_elasticity"] < 0)).sum())),
                              med_elasticity=("mp_elasticity", "median"),
                              med_dev_red=("deviance_reduction", "median"),
                              med_loo_without=("loo_r2_tons_without_mp", "median"),
                              med_loo_with=("loo_r2_tons_with_mp", "median"))
summ.to_csv(OUT / "six_summary.csv")
pd.set_option("display.width", 200)
print(summ.round(3))
print(d[d.alpha.isin([0.5, 2.0])][["commodity", "alpha", "mp_elasticity", "ci_low", "ci_high", "p",
                                   "loo_r2_tons_without_mp", "loo_r2_tons_with_mp"]].round(3).to_string(index=False))
