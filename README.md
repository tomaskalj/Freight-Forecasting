# TR-GY 6113 Project

This repository contains the code for our final project on freight demand forecasting for TR-GY 6113: Forecasting Urban Travel Demand at New York University.

### Pipeline
Run from the repository root, in this order:

1. `python get_distances.py` writes `data/state_distances.csv`.
2. `python freight_generation.py` writes forecast productions and attractions to `generations/`.
3. `python freight_distribution.py` writes calibrated deterrence parameters and forecast OD matrices to `distribution/`.
4. `python generate_figures.py` and `python generate_forecast_figures.py` write figures to `figures/`.
5. `python market_potential.py` tests whether access to markets in other states explains freight generation, and writes its tables to `market_potential/`.

### Authors
Tomas Kaljevic, Ahir Verma
