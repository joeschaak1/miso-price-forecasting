# MISO DA–RT Spread: Structure-Based Price Modeling

**Question.** Can a physics- and structure-based model of MISO wholesale prices give a tradeable signal on the day-ahead (DA) minus real-time (RT) spread,
the quantity virtual traders profit from? The project brief is in `CLAUDE.md`. Negative results are reported as carefully as positive ones.

## Summary

**Short answer:** physics explains MISO prices very well *after the fact*, but most of what public data can say *before the DA bid deadline* is already in
the DA price. One small edge survived two independent pre-registered out-of-sample tests: a **node-minus-hub congestion pair** in the Upper Midwest, worth about
**$0.5–1.0 per MWh pair before costs**. Whether it is profitable depends on a settlement detail (RSG netting) that MISO's documents support but that is not
verified against a bill. A forward test is registered for Dec 2026 – May 2027.

### Results at a glance

All strategies trade 1 MW virtual positions, decide at 10:00 EPT on D−1 with data available then, and are evaluated walk-forward. $/MWh is per traded MWh
(per MWh *pair* for the pair trades). "Pre-registered" means the rule and pass/fail criteria were frozen in `docs/` before the test data was examined.

| # | Strategy (notebook) | Test period | Before costs | After costs | Verdict |
|---|---|---|---|---|---|
| 1 | Always inc at MINN.HUB (07) | Feb 2016 – May 2025 | +$0.33 | −$0.29 base | **Loses** |
| 2 | Selective hub inc, top 20% of a GBM (05, 07) | Feb 2016 – May 2025 (held out, pre-registered rule) | +$1.47 | +$0.85 base, −$1.15 stress | **Fails** registered criterion; 9 of 10 best days in three cold snaps |
| 3 | HRRR physics wind signal at wind nodes (08) | Apr 2023 – Nov 2026, pre-registered | −$0.43 | −$0.81 base | **Fails**: DA already prices it |
| 4 | Node-minus-hub congestion pair, 60 nodes (09) | Dec 2024 – Nov 2026, pre-registered | **+$0.97** (P≤0 = 0.025) | +$0.18 un-netted, +$0.68 netted | **Passes** primary |
| 5 | Structural constraint forecast via shift factors, Iowa (10) | Jul 2023 – Nov 2024, development | −$0.10 to −$0.35 | — | **Stopped** before confirmation |
| 6 | Tail classifiers / tail features for the pair (11) | Jul 2023 – Nov 2026, design | ≈ $0 | — | **Dropped** |
| 7 | Node-minus-hub pair, 46 nodes, no wind (11) | **2019–2022, never examined, pre-registered** | **+$0.48** (P≤0 = 0.002) | −$0.31 un-netted, +$0.19 netted | **Passes** primary; positive every year |

Pair costs: $0.79 per pair if each leg pays its full cost; **$0.29 if MISO nets the RT RSG charge across a balanced book**, which its settlement formulas indicate
(`docs/backtest_rules.md`).

### What was learned
1. **The hidden grid can be inferred from public data.** Regressing nodal congestion prices on published shadow prices recovers shift factors that predict
   held-out nodal congestion with median R² 0.89 (DA and RT) given the shadow prices. They are physically sensible (no |SF| > 1, clustered by control area) and
   stable (DA vs RT r = 0.93) (notebook 03). For Iowa node-minus-hub congestion the out-of-sample R² is 0.78 (DA) and 0.64 (RT) (notebook 10).
2. **A free physics wind forecast beats MISO's published forecast at times,** e.g. July 2025 North MAE 1,316 vs 1,620 MW, and predicts MISO's error
   (r ≈ 0.34 over 2023–25) (notebooks 06, 08).
3. **But the market already knows.** DA-cleared wind departs from MISO's forecast in the same direction as the physics model (r = 0.39). The physics signal is
   unrelated to prices at the nodes where wind matters (notebook 08). Constraint-level DA−RT shadow-price gaps are dominated by rare RT surprises that nothing
   public anticipates. The predictable part is on the DA side, which the market sets itself (notebook 10).
4. **Hub-level "edges" are cold-weather risk premia.** They come from DA overshooting in Winter Storm Uri (2021), Jan 2024 and Jan 2026, and are about the size of
   trading costs (notebook 07).
5. **The edge that survives is local and one-sided.** Node-minus-hub pairs remove the system energy price and halve the noise. A plain gradient-boosting
   regression on lagged node−hub spreads and congestion finds hours when RT congestion at Upper-Midwest nodes will exceed DA's price. Nearly all of the profit
   is on the dec-node / inc-hub side. More elaborate models (structural, tail classifiers, wind features) did not improve on it.
6. **Costs decide everything.** Every edge found is the same order as virtual-trading costs. The make-whole (RSG) charge dominates those costs, and its netting
   rules matter as much as the model.

### How the test was kept honest
- **No look-ahead:** the DA bid deadline (10:30 EPT on D−1, from MISO's BPM-002) fixes the decision time. Every feature carries an availability timestamp that is
  checked against it (`src/backtest/rules.py`, `check_no_lookahead`). Forecasts are used *as issued* (latest MISO report before the deadline).
  Tests perturb future data to prove features don't see it.
- **Walk-forward only:** monthly expanding refits with a 2-day outcome gap. Trading thresholds come from earlier out-of-sample predictions only.
- **Realistic costs:** Schedule 17/24 fees, RSG distribution (flat low/base/stress scenarios, year-specific market-monitor rates, and the netting analysis).
- **Pre-registration:** five documents in `docs/` freeze rules and criteria before data is examined. Every variant tried is reported, including failures. Results
  were appended without changing the specification.
- **Uncertainty:** day-block bootstrap CIs and one-sided P(≤0). P&L is always reported excluding the best 10 days, because rare events dominate electricity spreads.
- **Bugs disclosed:** two mistakes caught by tests (a truncated shift-factor estimate in notebook 10, and a loader that would have dropped forward months) are documented
  where they occurred.

### Open items
1. **Confirm RSG netting** for a balanced virtual book with a settlement statement or a MISO participant. This decides whether the pair rule is a trade.
2. **Forward test** (registered): pair rule and hub rule, Dec 2026 – May 2027 (`docs/preregistration_forward_pair_rule.md`, `docs/preregistration.md`).
3. Not pursued: the learned merit-order model (angle 3 in `CLAUDE.md`). It explains DA price levels, not the DA−RT spread.

### Repository map
| Path | Contents |
|---|---|
| `notebooks/01–11` | Analysis, one question per notebook (index below in the detailed log) |
| `src/data/` | Downloaders/parsers: MISO LMPs (daily + monthly archives back to 2015), binding constraints, MOM wind forecasts, fuel mix, EIA-860/930, HRRR |
| `src/features/` | Look-ahead-checked features: hub (`build.py`), wind (`wind.py`), node-minus-hub and tail (`node_spread.py`) |
| `src/models/` | Shift factors, wind power curves, wind signal tests, congestion-spread and structural models |
| `src/backtest/` | Deadline/timing rules, costs, walk-forward and trading rules |
| `scripts/` | `reproduce.sh` (full rebuild) and the model runs behind notebooks 08–11 and the forward test |
| `docs/` | Backtest rules (deadline, costs, RSG netting) and pre-registrations with appended results |
| `tests/` | 42 tests: time zones, deadlines, parsers, look-ahead, model recovery on synthetic data |

## Setup

```bash
python3.12 -m venv .venv            # Python 3.11+
.venv/bin/pip install -r requirements-lock.txt   # exact environment used for all results (requirements.txt: direct deps only)
.venv/bin/python -m pytest -q tests
scripts/reproduce.sh all            # downloads, model runs, notebooks, in dependency order (see the script header)
```

`scripts/reproduce.sh` has three stages: `data` (cached public downloads, about 35 GB transferred and 2 GB stored), `derive` (the model runs behind notebooks 08–11)
and `notebooks`. Model runs use fixed seeds and reuse the frozen node lists committed in `data/processed/*.csv`, so the pre-registered scripts reproduce the
registered numbers exactly (verified 2026-12-20; the forward-test runner re-checks this on every run). Everything else in `data/` is regenerated.

> macOS python.org builds ship without a CA store. `src/data/miso_lmp.py` points `SSL_CERT_FILE` at `certifi`'s
> bundle so HTTPS verification stays on.

## Data

```bash
# ~20 min, ~0.6 GB: every MISO CPnode, DA ex-post + RT final hourly, one parquet per day
.venv/bin/python -m src.data.miso_lmp --start 2024-12-01 --end 2026-11-30
```

- Raw cache: `data/raw/lmp/{da,rt}/YYYY-MM-DD.parquet` (all ~2,500 nodes; reused for nodal shift-factor work)
- Hub series: `data/processed/minn_hub_da_rt_hourly.parquet` (DA, RT, components, `spread = DA − RT`)
- Binding constraints:
  ```bash
  .venv/bin/python -m src.data.miso_constraints --start 2024-12-01 --end 2026-11-30   # add --refresh-current to update this year's file
  ```
  Raw yearly CSVs are in `data/raw/constraints/` (~285 MB). Processed outputs: `constraints_da_hourly`, `constraints_rt_5min`,
  `constraints_rt_hourly` (mean of 5-minute μ, non-binding intervals = 0) and `constraint_dim`. MISO's raw files are parsed directly
  because gridstatus 0.37.0 mis-times the last RT interval of each day by 24 h. Anomalous IDs in the yearly files are repaired. Details are in the module docstring.
- Sub-regional power balance constraints (North–South RDT, which feed into MCC but are not in the binding-constraint reports):
  `.venv/bin/python -m src.data.miso_pbc` (daily files only, cached in `data/raw/pbc/`).
- Wind (`src/data/miso_wind.py`): MISO's daily Multiday Operating Margin reports (hourly wind forecast as issued, 7 days ahead), MISO's yearly
  generation fuel mix (regional DA-cleared and RT wind, 2024–25) and EIA-930 MISO wind generation (through the latest month):
  `.venv/bin/python -m src.data.miso_wind --start 2024-12-01 --end 2026-11-30`.
- Daily operating margin by region (from the same MOM reports): `.venv/bin/python -m src.data.miso_mom`.
- MISO wind fleet from EIA-860 (coordinates, capacity, hub height, LMP node): `.venv/bin/python -m src.data.eia860`.
- HRRR 80 m wind at farm locations (06z run of D−1, f23–f46; byte-range fetch, reduced to points in memory, about 50 KB/day stored):
  `.venv/bin/python -m src.data.hrrr --days 2025-01-01:2025-01-31 2025-04-01:2025-04-30 2025-07-01:2025-07-31`.
- Long LMP history, Mar 2015 onward, for MINN.HUB, all trading hubs and the study nodes. It comes from MISO's monthly archive zips (Mar 2015 – Dec 2022) and daily files (2023+),
  keeping only those nodes (57 MB): `.venv/bin/python -m src.data.miso_lmp_hist --start 2015-03 --end 2024-12`.
  (Archives go back to Apr 2005; DA before Mar 2015 is the pre-ELMP `YYYYMM_da_lmp_csv.zip` format, not used.)
- Node panels (hours × nodes, DA/RT congestion and LMP for all Upper-Midwest nodes + 8 hubs): `.venv/bin/python -m src.data.node_panel`.
- Long-history node panel (all ~780 panel nodes, 2017–2024 from archives; 482 MB): `.venv/bin/python -m src.data.miso_lmp_hist --panel --start 2017-01 --end 2024-11`.
- Constraints 2023–2026 (separate `_long` files): `.venv/bin/python -m src.data.miso_constraints --start 2023-01-01 --end 2026-11-30 --suffix _long`.
- Full HRRR history used in notebook 08: `.venv/bin/python -m src.data.hrrr --days 2023-01-01:2026-11-30` (about 25–30 GB transferred, 80 MB stored).
- Node-minus-hub feature table for notebook 11 / the forward test: `PYTHONPATH=. .venv/bin/python scripts/build_node_features_long.py`.
- Timestamps: `interval_start_utc` is the key. MISO market time is EST (UTC−5) all year, and `interval_start_est` is kept
  for readability. The conversion is covered by tests, including the US DST-switch days.

## Backtest rules

`docs/backtest_rules.md` (enforced by `src/backtest/rules.py`):
- **Deadline:** virtual bids for day D are due by **10:30 Eastern *Prevailing* Time on D−1**. MISO data is in EST, so that is 09:30 EST in summer.
  Backtests decide at 10:00 EPT, and `assert_no_lookahead` rejects later features.
- **Costs per cleared MWh** (Schedule 17 + Schedule 24 + RSG distribution):

  | Scenario | inc | dec |
  |---|---|---|
  | low | $0.28 | $0.13 |
  | base | $0.62 | $0.17 |
  | stress | $2.62 | $0.87 |

  These are the same order as the average spread, so every result is reported under all three scenarios.

## Detailed log (notebook by notebook)

### Phase 1, steps 1–3: MINN.HUB spread EDA — `notebooks/01_minn_hub_spread_eda.ipynb`

24 months (Dec 2024 – Nov 2026), 17,520 hours, no gaps.

- **Median spread +$3.8/MWh (DA > RT in 67% of hours), but mean only +$1.5 and not significant** (HAC t ≈ 1.2).
  RT scarcity spikes (19 hours above $1,000, max $6,675) cancel the typical DA premium. A naive "always inc" strategy
  is short-volatility.
- **Fat tails:** excess kurtosis about 2,500. The top 1% of hours hold 26% of total |spread|. Use MAE/pinball loss plus explicit tail-risk metrics.
- **Diurnal structure:** evening (HE17–20) DA premium of +$10–25 in summer and fall, recurring in both years.
- **Negative prices are mainly an RT phenomenon** (1.9% of hours vs 0.14% DA), concentrated in spring and overnight/midday. This is a hook for the wind-forecast-error angle.
- **At the hub, energy drives the spread.** Congestion explains about 2% of spread variance overall and about 24% outside the top-1% tail hours.
- **Little persistence at usable lags (≥ 48 h).** Only a trailing hour-of-day median beats the zero forecast (MAE $18.0 vs $19.0).

### Phase 1, step 4: binding constraints — `notebooks/02_binding_constraints.ipynb`

- **Something is almost always binding:** ≥1 DA constraint in 99.9% of hours (median 13), ≥1 RT constraint in 93% of 5-minute intervals (median 4).
- **Long tail:** about 3,900 DA and 2,400 RT constraints. The top 100 carry about 50% of Σ|μ|. The biggest single constraint is Forman–Hankinson–Wahpeton on the ND–MN border.
- **Upper Midwest (MN/ND/SD/IA) elements carry about 40% of DA and 37% of RT Σ|μ|.**
- **Penalty-priced (violated) RT intervals:** 8% of binding intervals, but 36% of RT Σ|μ|.
- **DA and RT disagree:** 54% of RT Σ|μ| comes from constraint-hours that weren't binding in DA. This is the congestion part of the spread.
- **MINN.HUB's MCC co-moves most with *distant* (Chicago/Wisconsin/Missouri) constraints.** MCC is relative to MISO's reference,
  and Minnesota is on the export side.
- **The structure isn't stationary.** About 42% of year-2 Σ|μ| is on constraint IDs unseen in year 1 (about 22% when keyed by monitored element).
  Out-of-sample R² for hub MCC is 0.58 (DA) and 0.42 (RT) with ridge, and RT OLS fails.

### Phase 1, step 5: inferred shift factors — `notebooks/03_shift_factors.ipynb`, `src/models/shift_factors.py`

41 Upper-Midwest nodes (seeded random draw stratified by control area, `src/models/sf_nodes.json`) + 4 contrast hubs.
Hyperparameters were tuned on Jun–Nov 2025 and scored once on the held-out year Dec 2025 – Nov 2026.

- **The physics holds.** MCC = +Σ SF·μ in MISO's sign convention (μ ≤ 0). With all binding constraints plus the North–South RDT, the in-sample R² is 0.999
  within a month, and MCC is exactly $0 when nothing binds.
- **Out of sample** (weekly refits, MCC predicted from *realised* shadow prices): **median R² 0.89 in DA and RT** (p10 0.82), with MAE about $3.5 against
  an MCC σ of about $25. A hierarchical ridge (constraint SF = monitored-element SF + ID deviation, with decaying weights) beats plain ridge (0.85 / 0.82).
- About 82% of the remaining error falls in hours with a binding element unseen in training (about 10% of Σ|μ|). The R² in other hours is 0.93.
- **The SFs are physically sensible and stable.** No |SF| > 1. They cluster by control area. NDEX is ≈ 0.55 for ND nodes and MWEX ≈ 0.1–0.14 for MN nodes.
  DA- and RT-estimated SFs agree (r = 0.93), and so do the two half-years (r = 0.98). **DA SFs predict RT MCC with R² 0.80.**
- **MISO South hubs fail** (R² ≈ 0.3). They carry MCC ≈ $41 when nothing published binds, which implies an unpublished driver. Open issue.
- This is a structural test, not a forecast. **Forecasting nodal congestion reduces to forecasting shadow prices for a few hundred constraints.**

### Angle 2, step 1: MISO's wind forecast accuracy — `notebooks/04_miso_wind_forecast_accuracy.ipynb`
- **Leakage handling.** The usable forecast for day D is the latest report issued by 10:00 EPT on D−1 (`src/features/wind.py::asof_forecast`).
  That is normally the file dated D−2, with a median lead of 41 h. 17 of 737 files were re-posted after the cutoff and fall back to D−3.
- **Accuracy.** At that lead, MAE is **1,713 MW** (about 5% of the 31 GW installed) with r = 0.94. That compares with 4,499 MW for a 28-day hour-of-day mean and 5,206 MW for persistence.
  The D−1 file, issued after the DA close, is 20% better. Lead time matters, and the bar to beat is high.
- **Bias.** MISO forecasts more wind than arrives, by about +570 MW overall. The bias is about +1,000 MW from June to September and near zero in winter.
  It reaches +1,650 MW in negative-price hours, consistent with forecasting potential output while actuals are curtailed.
  Correcting with a trailing bias computed from data available at bid time improves MAE by only 3%.
- **The DA market schedules about 1,360 MW *less* wind than arrives** (2024–25), about 1.9 GW below MISO's forecast. This is a structural
  reason for RT prices to undershoot DA, consistent with the positive median spread. North (MN/ND/SD/IA) holds 74% of the wind and most of the error.
- **Ceiling on the value of a better wind forecast.** The MISO-wide miss correlates with the MINN.HUB spread at Spearman −0.22 (Pearson ≈ 0; spikes dominate).
  Knowing the miss *perfectly* would earn $1.9/MWh after base costs at MINN.HUB, against $0.9 for always-inc; trading only misses above 2 GW earns about $4/MWh.
  A real forecast captures a fraction of that. Gains will have to come from specific regimes (summer nights, icing, ramps, curtailment) and from
  regional targets, not from average skill.

### First walk-forward backtest — `notebooks/05_walkforward_baselines.ipynb`, `src/features/build.py`, `src/backtest/walkforward.py`
- **Setup.** 36 features, each available before 10:00 EPT on D−1 and checked by `check_no_lookahead`: calendar, DA D−1 and RT D−2 price lags,
  MISO's as-of wind forecast, and MISO's peak-hour operating margin. Monthly expanding-window refits. Test period Jun 2025 – Nov 2026 at MINN.HUB, 1 MW per hour.
- **Trading the predicted median does not beat always-inc**, which earns +$1.17/MWh at base costs, −$0.83 at stress, and $15.3k at base in total.
  The quantile GBMs inc about 90% of the time. Wind and margin features add nothing measurable
  (price+wind vs price: +$2/day, 95% CI −$10 to +$15).
- **A few days decide everything.** The Jan 2026 cold snap and 17 Sep 2026 each swing a 1 MW position by about $9–10k.
- **Median skill is not mean skill.** GBM rank correlation with the realised spread is +0.27, and the realised median rises from $1.7 to $15 across quintiles. The mean, which drives P&L,
  is flat except in the top quintile. RT spikes are only weakly predictable at D−1 (AUC about 0.65–0.70 hourly, about 0.6 daily; mostly hour of day).
- **One weak lead, pre-registered rather than claimed.** Inc only in the top 20% of the model's predictions, with the threshold taken from earlier months only.
  gbm_price earns $8.99/MWh at base costs ($20.8k over 518 days, about $40/day) and stays positive at stress, while no-model hour-of-day selection rules earn $0.2–1.7/MWh.
  **But the profit is concentrated in one event.** The three best days (25–28 Jan 2026, one cold snap) earned about $15.6k. Without them the total falls to about
  $5.2k (base) or $0.7k (stress): it roughly breaks even after costs apart from that event. The t-statistic is about 1.0, and confirming an edge this size would take about 5 years of
  data at base costs. The rule was also chosen after seeing the data, so it is frozen in `docs/preregistration.md` and will be scored once on Dec 2026 – May 2027.
  That window may contain no comparable event, so an inconclusive result is likely.

### Angle 2, step 2: HRRR physics wind pilot — `notebooks/06_hrrr_wind_pilot.ipynb`, `src/models/wind_power.py`
- **Pilot:** Jan, Apr and Jul 2025 (2,208 h), 427 EIA-860 generators (32.5 GW) on 312 HRRR cells. About 5 GB transferred, 5 MB stored.
  The model is a generic smoothed plant power curve, shear-adjusted, **with no fitting to MISO data**.
- **Raw:** the physics model **beats MISO's vendor forecast in July** (North MAE 1,316 vs 1,620 MW). It is about 15–20% worse in Jan/Apr (no icing model, generic curve).
- **The physics − MISO disagreement predicts MISO's error:** r = 0.30 (Jan), 0.35 (Apr), **0.69 (Jul)**, positive in every region and month.
- **Blend** MISO + w·(physics − MISO), with w fitted on the other months: beats MISO **in every held-out month** in North, by +5% / +8% / +17% MAE.
- **No price signal at MINN.HUB in the pilot.** The predicted miss has Spearman −0.02 with the spread. Even the realised wind surprise relative to the DA-cleared
  schedule barely moves the hub spread (+0.07). Beating MISO's forecast is not the same as beating the market's expectation.

### Eleven-year backtest — `notebooks/07_long_history_backtest.ipynb`
- **Data:** 103,032 hours of MINN.HUB DA/RT, Mar 2015 – Nov 2026, with no gaps. The archive matches the existing cache exactly on the Dec 2024 overlap.
  Price and calendar features only. Walk-forward from Jan 2016.
- **The DA premium is recent and unstable.** The median spread was about $0.3–0.4 in 2015–17 and $2–4 since 2022. The mean is small and turns negative in 2020, 2023 and 2024.
  Spread volatility is up about 10× since 2015. The 2025–26 sample behind notebooks 01–05 is atypical: it holds the two highest annual mean spreads.
- **Always-inc fails over history:** −$23k (−$0.29/MWh) at base costs over Feb 2016 – May 2025, and far worse at stress.
- **The pre-registered selective rule, on data it never saw** (Feb 2016 – May 2025):
  - Gross edge about **$1.47/MWh** (always-inc: $0.33). Net **+$0.85/MWh at base costs** (+$20k, t ≈ 1.3, P(loss) ≈ 0.09), **−$1.15/MWh at stress costs**.
  - So it fails the registered primary criterion historically. Break-even all-in cost is about $1.5/MWh.
  - It is positive at base costs in 10 of 11 years. The gross edge rises with selectivity (top 30% / 20% / 10%: $0.99 / $1.47 / $3.01 per MWh; exploratory).
- **Where the profit comes from:** 9 of its 10 best days are in three extreme-cold events (Uri Feb 2021, Jan 2024, Jan 2026). It seems to profit when DA overshoots during cold-weather scarcity.
  Excluding the 10 best days leaves about +$1k.
- **Notebook 05's $8.99/MWh was flattered by its short training sample.** Trained on the long history, the same 2025–26 period gives $2.57/MWh.
- **With year-specific costs** (IMM-reported annual RT RSG, $0.11–1.31/MWh by year): the registered rule nets **+$0.65/MWh** historically (t ≈ 1.0). It loses if event-day
  RSG runs about 3× the annual average. Always-inc: −$0.31/MWh.
- **Bottom line at MINN.HUB:** public price information buys a small gross edge (about $1–3/MWh, larger for more selective trading) that is roughly the size of plausible
  virtual costs. Whether it is tradeable hinges on real RSG rates, which makes replacing the flat cost assumptions with MISO's historical daily RSG rates the top open item.

### Physics wind signal at the node level — `notebooks/08_node_wind_signal.ipynb`
- **Pilot (3 months, exploratory).** The physics−MISO signal lined up with DA−RT spreads at Iowa wind nodes (MEC, ALTW). The held-out top-minus-bottom tercile gap was
  +$3–4/MWh, which was not significant.
- **Pre-registered confirmation** (`docs/preregistration_node_wind.md`): the full HRRR 06z D−1 history (Jan 2023 – Nov 2026, 1,430 days), a strict monthly walk-forward,
  K = 20 nodes, pilot months excluded. **It fails: −$0.43/MWh gross** (CI [−1.45, +0.64]), −$0.81 at base costs, −$2.13 at stress, over 41 months.
  The pilot months were a favourable draw. The edge was mostly positive until mid-2024 and mostly negative after.
- **Why:** each link holds, but the chain doesn't. Physics predicts MISO's forecast miss (r = 0.34), and the miss moves Iowa spreads (r = 0.29), but **the DA market
  already leans the same way as physics** (DA-cleared wind − MISO forecast vs physics − MISO forecast: r = 0.39). Beating MISO's *published* forecast is not
  the same as beating the *market's* forecast. The part that moves prices is what nobody predicted.

### Congestion-spread trades (node minus hub) — `notebooks/09_congestion_spread.ipynb`
- **Trade:** inc at a node + dec at MINN.HUB, or the reverse. The energy price cancels, leaving a bet on DA-vs-RT congestion differences. The hub hedge
  halves the spread's volatility (median SD $30 → $16.5). Each pair costs one inc plus one dec ($0.79 base, $3.49 stress).
- **Design:** 60 Upper-Midwest nodes, one pooled gradient-boosting model (lagged node−hub spreads and congestion, calendar, wind forecasts), developed on
  Jan 2023 – Nov 2024 (5 variants × 3 thresholds, all reported), then frozen in `docs/preregistration_congestion_spread.md`, then run once on Dec 2024 – Nov 2026.
- **Result: the primary criterion passes, narrowly.** **+$0.97 per pair-MWh gross** on the two unseen years (one-sided P(≤0) = 0.025), replicating development.
  This is the project's first pre-registered evidence of out-of-sample price predictability. It is strongest at Iowa nodes (ALTW/MEC about $1.6–1.7 gross).
- **Not a demonstrated profit:** net +$0.18 at base costs (not significant), +$0.40 with IMM-year RSG, −$2.52 at stress. One day (22 Jun 2025) is a third of the gross.

### Structural congestion forecast, Iowa nodes — `notebooks/10_structural_congestion.ipynb` (stopped at development)
- **Idea:** forecast a few key constraints' DA−RT shadow-price gaps and map them to 40 Iowa nodes through inferred shift factors: r̂ = ΔSF · Δμ̂.
- **The structure is right.** With *realised* shadow prices, out of sample, the shift factors explain 78% of Iowa node-minus-hub DA congestion, 64% of RT
  congestion and about 50% of the pair P&L. Swan Lake–Wilmarth alone explains about 12%; the top 15 elements about 25%.
- **The forecast fails, so no confirmation run was made.** Development walk-forward (Jul 2023 – Nov 2024): structural top-15 −$0.10 and top-25 −$0.35 gross per
  pair-MWh, against +$0.89 for the notebook 09 model on the same nodes. Adding the structural forecast to that model makes it worse.
- **Why:** constraint-level DA−RT gaps are dominated by rare, large RT binding events (top 1% of hours = 20–37% of |Δμ|) that are not visible before the
  DA close. The predictable part (DA binding persistence) is on the DA side of the gap, which the market prices itself.
- A shift-factor bug (only the element part of the hierarchical ridge was kept, about 77% of the true value) was caught by a new unit test and fixed before these results.

### Improving the pair rule: costs, tail models, 2019–2022 backcast — `notebooks/11_pair_rule_backcast.ipynb`
- **Costs: RSG appears to net across a balanced pair.** MISO's settlement guide builds the RT RSG deviation charge from a participant's *net* virtual supply,
  so a balanced inc/dec pair would cost about **$0.29** (fees on both legs + DA RSG on the dec), not $0.79. This is a reading of the documents, not a settled bill.
  See `docs/backtest_rules.md`.
- **Model: complexity didn't help.** On 2023–2026, tail classifiers (P(|r| > $20/$50)) earned about $0 and tail features made the regression worse. The plain
  regression on lagged node−hub spreads and congestion stays best. Its whole edge is on the **dec-node / inc-hub** side (RT congestion exceeding DA's price).
- **Held-out backcast, 2019–2022** (node data never examined; pre-registered in `docs/preregistration_backcast_2019_2022.md`; 46 nodes; trained from 2017):
  **PASS.** Gross **+$0.48/pair-MWh** (P(≤0) = 0.002), positive in all four years, robust to dropping the 10 best days and Winter Storm Uri. Dec side only:
  +$0.73 (P = 0.003), but uneven (2022 +$1.74, 2020 −$0.07). Net at netted base cost: +$0.19 both sides, +$0.44 dec side (P = 0.12 / 0.06). At un-netted costs both lose.
- **Status:** the node-minus-hub congestion edge has passed two independent pre-registered tests (2019–2022, and Dec 2024 – Nov 2026 in notebook 09)
  covering six years. Its profitability depends on whether RSG nets across the pair.

### Status of earlier "next steps"
Superseded by **Open items** in the summary. For the record:
- HRRR: the 06z D−1 run (f23–f46) is posted by about 07:45 UTC, before the decision time. The full Jan 2023 – Nov 2026 pull was done (1,430 days, 80 MB of point data).
- Wind node test, constraint forecasting and the DA-cleared-wind question: done (notebooks 08 and 10). Wind is closed as a DA–RT signal with public data.
- Icing and stability-dependent shear for the power curves: not done. They would improve wind MAE in winter but not the trading conclusion (the DA market prices the signal).
- Hub rule: daily RSG rates for its trading days were not found publicly. Its forward test stands as registered. The exact BPM-002 deadline text and a cross-check
  of RT spike hours against 5-minute data remain minor open checks.
