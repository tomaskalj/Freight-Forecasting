"""National totals of productions (P) and attractions (A) by commodity, scenario and year.
Run from the repo root after freight_generation.py. argv[1] = output CSV (e.g. presentation/scenario_figures/scenario_totals.csv)."""
import sys

import pandas as pd

LABELS = {1: "Live animals/fish", 21: "Pharmaceuticals", 28: "Paper articles",
          31: "Nonmetal min. prods.", 32: "Base metals", 35: "Electronics"}

faf = pd.read_csv("data/state/FAF6.0_State.csv", usecols=["sctg2", "trade_type", "tons_2022"])
base = faf[(faf.trade_type == 1) & faf.sctg2.isin(LABELS)].groupby("sctg2")["tons_2022"].sum()

rows = []
for code, label in LABELS.items():
    for side in ("P", "A"):  # domestic P and A totals are equal in the base year
        rows.append((label, side, "2022", 2022, base[code]))
for scenario in ("low", "baseline", "high"):
    for year in (2030, 2040, 2050):
        for side, name in (("P", "productions"), ("A", "attractions")):
            g = pd.read_csv(f"generations/{scenario}/{name}_{year}.csv")
            for label in LABELS.values():
                rows.append((label, side, scenario, year, g[label].sum()))
pd.DataFrame(rows, columns=["commodity", "label", "scenario", "year", "tons"]).to_csv(sys.argv[1], index=False)
