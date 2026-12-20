# Pre-registered test: selective inc at MINN.HUB

**Registered 2026-12-19, before any data after 2026-11-30 was examined.**

## Why pre-register
In the walk-forward backtest (notebook 05, test period Jun 2025 – Nov 2026), we tried a selective rule after looking at
the quintile results: inc only when the model's predicted median spread is in the top 20% of its past predictions.
It looked strong:
- gbm_price earned $8.99/MWh at base costs, about $20.8k for 1 MW over 17 months on 2,312 MWh.
- It stayed positive at stress costs.
- No-model hour-of-day rules earned $0.2–1.7/MWh.

Because the rule was chosen after seeing the data, that result is in-sample with respect to the *rule choice*. The only
honest confirmation is data the rule has never touched.

## The frozen specification
- **Node / product.** MINN.HUB, hourly DA vs RT final, 1 MW virtual supply (inc) per selected hour, no decs.
- **Model.** `GBMSpec("gbm_price", feature_columns(X, ("calendar", "price")))`, a quantile-loss median from `src/backtest/walkforward.py` with
  its current hyperparameters. Monthly expanding-window refits, with a 2-day outcome gap.
- **Rule.** `selective_inc_positions(pred, pct=0.8)`. The threshold is the 80th percentile of all earlier out-of-sample predictions
  (from Jun 2025 onward).
- **Costs.** All three scenarios in `src/backtest/rules.py` as of this date. **Primary metric: total P&L at *stress* costs.**
- **Secondary.** gbm_price_wind with the same rule, to test whether wind adds anything.
- **Evaluation window.** Operating days 2026-12-01 through 2027-05-31 (6 months), scored once, when the data is complete.
- **Success criterion.** Total stress-cost P&L > 0 **and** $/MWh at base costs > always-inc's $/MWh over the same window.
  Report the weekly-block bootstrap CI regardless of outcome.
- **Nothing in this file changes after registration**, except appending the result below.

## Addendum, 2026-12-19 (after registration; does not change the specification above)
Added after a closer look at the *in-sample* result. No data after 2026-11-30 was examined. The rule, model, costs, window and success
criterion above are unchanged.

- **The in-sample profit is concentrated in one event.** Over 518 days (2025-07-01 to 2026-11-30), gbm_price earned $20.8k at base costs
  (about $40/day) and $16.2k at stress. The three best days (2026-01-25, -26 and -28, all in the January 2026 cold snap) earned about $15.6k.
  **Without them, the total is about $5.2k (base) and $0.7k (stress).** Apart from that event, the rule roughly broke even after costs.
- **Statistical strength is low:** a t-statistic of about 1.0 (base) and 0.8 (stress) on weekly blocks. Confirming an edge this size would need about 5 years (base) or 8 years (stress) of data.
- **Implication for the test.** The 6-month window may contain no comparable cold-snap or scarcity event. If so, the success criterion may be met or missed
  mostly by ordinary-day noise, and the result should be reported as **inconclusive about the event-driven component**, whatever the sign.
  The result section below must report P&L with and without the window's three best days, and note whether any scarcity event occurred.
  These are extra disclosures; the primary criterion is unchanged.

## Addendum 2, 2026-12-19 (historical check and a clarification; the specification above is unchanged)
- **Clarification (training data for the forward test).** "Monthly expanding-window refits" means training on the feature table as it existed at
  registration, `build_features()`, which starts 2024-12-01, extended forward as new months arrive. A variant trained on the long 2015+ history
  (notebook 07) is reported separately and does not replace the registered model.
- **Historical out-of-sample check (not part of the registered test, but disclosed because it bears on it).** On Feb 2016 – May 2025, data not
  examined when the rule was chosen, the same rule (model trained on the long history) earned +$0.85/MWh at base costs but **−$1.15/MWh at stress costs**.
  The registered primary criterion would have **failed** on that period, and the secondary would have passed. Its gross edge was about $1.47/MWh, and 9 of its 10 best days fell in three
  extreme-cold events (Feb 2021, Jan 2024, Jan 2026). Details: `notebooks/07_long_history_backtest.ipynb`.
- **Implication.** The forward test should be read alongside this historical result. A pass in a six-month window without a cold-weather scarcity event would be
  weak evidence; a fail would be consistent with history.

## Addendum 3, 2026-12-20 (cross-reference; the specification above is unchanged)
- A second strategy, the node-minus-hub pair rule, is registered for the same window in `docs/preregistration_forward_pair_rule.md`. The two tests are independent and each is judged on its own criteria.

## Result
_(to be appended after 2027-05-31)_
