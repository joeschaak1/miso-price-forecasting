# MISO Electricity Price Forecasting — Project Brief

## Goal
Build a physics-/structure-based model of MISO wholesale electricity prices (LMPs) and test whether it
produces a tradeable signal on the day-ahead (DA) vs. real-time (RT) spread. This is a portfolio project:
a rigorous, honest negative result is an acceptable outcome. Methodology and clarity matter more than profit.

## Background (short)
- MISO runs a DA market (hourly prices for the next day) and an RT market (5-minute prices).
- LMP = energy component + congestion component (MCC) + loss component (MLC), published per node/hub.
- Congestion physics: MCC at node n, hour t ≈ -Σ_k SF[n,k] · μ[k,t]
  where μ[k,t] is the shadow price of binding constraint k and SF[n,k] is node n's shift factor on k.
  (Sign conventions differ by source — verify against the data.)
- The full network model (which would give SF directly) is confidential (CEII), so we must infer it.
- Virtual bids profit from the DA–RT spread; that spread is the trading target.

## Three angles (build in this order)
1. **Inferred congestion structure.** Estimate shift factors SF[n,k] by regressing each node's published
   congestion component on published binding-constraint shadow prices. Validate fit quality (R², residuals).
   Then forecasting nodal congestion reduces to forecasting which constraints bind and their shadow prices.
2. **Physics-based wind forecast error.** Run NOAA HRRR forecasts at wind farm locations (EIA-860 coordinates)
   through turbine power curves (cut-in, rated, cut-out, icing in winter). Compare to MISO's published wind
   forecast; the disagreement is a candidate signal for the DA–RT spread.
3. **(Later) Learned merit order** for the energy component, following Ghelasi & Ziel (2025),
   "A data-driven merit order: Learning a fundamental electricity price model" (arXiv:2501.02963),
   adapted to MISO using EIA-860/923 plant data and EIA fuel prices.

Baseline to beat / compare against: zero spread, seasonal naive, and gradient boosting with quantile loss.

## Data sources
- `gridstatus` (pip install gridstatus) — MISO class:
  - LMPs: `get_lmp(...)` with markets DAY_AHEAD_HOURLY, REAL_TIME_5_MIN, REAL_TIME_HOURLY_FINAL
    (columns include LMP, Energy, Congestion, Loss)
  - Binding constraints: `get_binding_constraints_day_ahead_hourly`,
    `get_binding_constraints_real_time_5_min`, yearly historical variants
  - Load, wind and solar forecasts/actuals (check available methods in the installed version)
- EIA-860 / EIA-923: plant capacity, fuel type, location, generation
- EIA natural gas prices (Henry Hub; regional hubs if available)
- NOAA HRRR forecasts — the `herbie` Python package is a common way to fetch them
- Starting location: Minnesota Hub (confirm exact node name in the data, likely "MINN.HUB"),
  then a set of nodes in MN / ND / SD / IA where wind-driven congestion is common.

## Hard rules
- **No look-ahead leakage.** Every feature used to predict a DA–RT spread must be available before the
  DA bid deadline the morning before the operating day (verify the exact deadline from MISO docs).
  Use forecasts *as issued at that time*, never actuals or later revisions.
- **Time zones.** MISO operates in EST year-round (no DST). Store timestamps in UTC internally,
  convert explicitly, and test the conversion.
- **Walk-forward evaluation only.** No random splits.
- **Realistic trading costs** in any backtest (virtual transaction fees, uplift/RSG charges — research
  current MISO values and document assumptions).
- Cache raw downloads to disk (parquet) so pulls aren't repeated; never commit large data files.

## Suggested repo layout
```
data/raw/        # cached downloads (gitignored)
data/processed/
src/data/        # download + cleaning
src/features/
src/models/      # shift-factor estimation, wind physics, baselines
src/backtest/
notebooks/       # EDA only; real logic lives in src/
tests/
README.md        # results written up honestly, including negative results
```

## Phase 1 tasks (start here)
1. Set up environment (Python 3.11+, gridstatus, pandas, pyarrow, scikit-learn, matplotlib, cvxpy).
2. Pull 1–2 years of hourly DA and RT LMPs for the Minnesota Hub; cache to parquet.
3. Compute hourly DA–RT spread; EDA: distribution, tails, negative prices, seasonality, hour-of-day.
4. Pull DA and RT binding constraints with shadow prices for the same period; count how often each binds
   and what share of total congestion each accounts for.
5. Pull congestion components for ~20–50 nodes in MN/ND/SD/IA and fit shift factors for frequently binding
   constraints; report fit quality per node.

## Context about me
Data science Master's (UMN), comfortable with Python, regression, time series, deep learning, and
weather/hydrology forecasting. Explain power-systems concepts when they come up; don't over-explain ML.
