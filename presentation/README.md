# Final report and presentation materials

Scripts, results and figures used in the final report and presentation, beyond the main pipeline in the repo root. Run every command from the repo root, after `freight_generation.py` and `freight_distribution.py` have written `generations/` and `distribution/`.

## Market potential, six study commodities (report Section 9.5)

The six-commodity version of `market_potential.py`: interstate attractions, the 49 contiguous zones, ln land area as a control, and α from 0.1 to 3.

```bash
PYTHONPATH=. python presentation/mp_six.py presentation/market_potential_figures
PYTHONPATH=. python presentation/mp_six_figures.py presentation/market_potential_figures presentation/market_potential_figures
PYTHONPATH=. python presentation/market_potential_figures/mp_border.py presentation/market_potential_figures
PYTHONPATH=. python presentation/market_potential_figures/mp_map_alpha.py 1.0 presentation/market_potential_figures/map_market_potential_a10.png
```

| Output | Content | Report |
|---|---|---|
| `six_by_alpha.csv` | Elasticity, 95% CI, p and held-out R² for each commodity and α | Tables 11 and 12 |
| `six_summary.csv` | Commodities significant and median held-out R², by α | Table 12 |
| `border_vs_distance.csv`, `border_neighbors.csv` | Border-only market potential and each state's neighbors | Section 9.5, robustness |
| `map_market_potential_a05.png` | Market potential map, α = 0.5 | Figure 12 |
| `mp_six_results_a05.png` | Elasticities and held-out R² by commodity, α = 0.5 | Figure 13 |
| `mp_six_alpha_scan.png` | Significance and held-out R² by α | Figure 14 |

## Scenario totals and distance bands (report Sections 8.4 and 9.2)

```bash
PYTHONPATH=. python presentation/build_scenario_totals.py presentation/scenario_figures/scenario_totals.csv
PYTHONPATH=. python presentation/totals_lines_figure.py presentation/scenario_figures/scenario_totals.csv presentation/scenario_figures/totals_by_scenario_lines.png
PYTHONPATH=. python presentation/scenario_figure.py presentation/scenario_figures/scenario_totals.csv presentation/scenario_figures/scenario_totals_by_commodity.png
PYTHONPATH=. python presentation/distance_bands_2022.py presentation/scenario_figures/tons_by_distance_band_2022.png
```

| Output | Content | Report |
|---|---|---|
| `scenario_totals.csv` | National productions and attractions by commodity, scenario and year | Tables 8 and 9 |
| `tons_by_distance_band_2022.png` | Share of 2022 tons by distance band, observed vs model | Figure 7 |
| `totals_by_scenario_lines.png` | Productions by year, one line per scenario | Figure 8 |
| `scenario_totals_by_commodity.png` | 2050 productions and attractions relative to 2022 | Figure 9 |

## Other numbers in the report

```bash
PYTHONPATH=. python presentation/report_numbers/report_numbers.py
PYTHONPATH=. python presentation/report_numbers/lin_levels.py
```

`report_numbers.py` prints the base-year tonnage table (Table 3), VIFs, PPML coefficients (Table A1), the PPML and log-log held-out R² (Tables 4 and A2), distribution validation (Table A3), Furness iterations and attraction scale factors, and 2050 mean trip lengths (Table 10). Its "linear" column uses logged predictors; the linear OLS reported in Tables 4 and A2 uses predictors in levels and comes from `lin_levels.py`. `report_numbers_output.txt` is a saved run of `report_numbers.py`.
