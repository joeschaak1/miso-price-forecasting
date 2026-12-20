# Pre-registration: node-level HRRR wind signal (confirmation test)

**Registered 2026-12-19, before any data outside the three pilot months (Jan, Apr, Jul 2025) was examined.**
The full 2023–2026 HRRR pull, the 2023–2024 node prices and the 2023–2024 MISO forecasts were being downloaded when this was written.
Exploration that motivated it: `notebooks/08_node_wind_signal.ipynb`.

## Frozen specification
- **Signal** (known at the DA decision time, 10:00 EPT on D−1): d = physics North-region wind forecast minus MISO's as-of North forecast.
  The physics forecast is HRRR 06z D−1, f23–f46, through `src/models/wind_power.regional_power` exactly as in notebook 06/08: no calibration, no icing term,
  generators counted from their EIA-860 online date. The MISO forecast is `features.wind.asof_forecast`, the latest MOM issue at or before decision time.
- **Universe:** nodes in the node panel with ≥ 95% non-missing DA−RT LMP spread over the evaluation window.
- **Rule:** `src/models/wind_signal.walk_forward_long_short` with K = 20 and min_train_months = 3. Monthly expanding window, using strictly earlier months only.
  Pick the K nodes with the highest Spearman correlation between spread and d, and d's tercile cut-points. In the test month, inc 1 MW at each node in top-tercile
  hours and dec in bottom-tercile hours.
- **Costs:** `rules.COSTS` base and stress (inc 0.62 / 2.62, dec 0.17 / 0.87 $/MWh).
- **Confirmation sample:** all test months from 2023-04 through 2026-11 **except** Jan, Apr and Jul 2025, which were seen in the pilot. Those months may be used
  for training. Hours missing HRRR or MISO forecast data are dropped.

## Criteria
- **Primary:** gross P&L per traded MWh > 0, with one-sided day-block bootstrap p < 0.05 (`P(≤0)` < 0.05).
- **Secondary:** net P&L > 0 at base costs, and at stress costs.
- **Reported regardless:** results by year and by season; P&L excluding the 10 best days; K = 10 and 50; the realised-miss ceiling where MISO actuals exist (through 2025).
  These are descriptive and do not change the verdict.
- **Not allowed before the verdict:** changing K, the terciles, the signal definition or the power-curve model. Improvements (icing, node-specific weighting)
  are reported separately as exploratory.

## Result (2026-12-19, after the full data was downloaded; run once, as specified)
- **Primary: FAIL.** Gross −$0.43/MWh over 41 confirmation months (1,247 days), 95% CI [−1.45, +0.64], P(≤0) = 0.79.
- **Secondary: FAIL.** Net −$0.81/MWh at base costs, −$2.13/MWh at stress (CI entirely below 0).
- **Robustness:** K = 10 gives −$0.44 and K = 50 gives −$0.33 gross. Excluding the 10 best days: −$25k. Seasons: winter −$3.03, summer −$0.53, spring +$0.72, autumn +$0.51 gross.
  Years: 2023 +$0.66, 2024 −$0.40, 2025 +$0.05, 2026 −$1.74. Ceiling (realised miss, through 2025): +$4.49 gross.
- **Exploratory diagnosis** (notebook 08 §4): the physics signal predicts MISO's forecast miss (r = 0.34), but DA-cleared wind already departs from MISO's
  forecast in the same direction (r = 0.39). The DA market prices most of what a public NWP model knows.
