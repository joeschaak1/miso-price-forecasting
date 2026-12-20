# Pre-registration: forward test of the node-minus-hub pair rule, Dec 2026 onward

**Registered 2026-12-20. No data from the test window existed when this was written** (MISO had published prices only through 2026-11-30 at most;
the window starts 2026-12-01).

## Evidence so far (for context; not part of the test)
- Notebook 09: 60 nodes, with wind features. Dec 2024 – Nov 2026: gross +$0.97/pair-MWh, P(≤0) = 0.025 (pre-registered, pass).
- Notebook 11: 46 nodes, price and calendar features only, trained from 2017. Held-out 2019–2022: gross +$0.48, P(≤0) = 0.002 (pre-registered, pass).
  Dec 2024 – Nov 2026 was used as design data for this version.

## Frozen specification (identical to the notebook 11 backcast)
- **Nodes:** the 46 in `data/processed/node_spread_nodes_long.csv` (frozen; `scripts/build_node_features_long.py` never re-selects once that file exists).
- **Pair:** inc at node / dec at MINN.HUB, or the reverse. Target r = (DA−RT)_node − (DA−RT)_hub (DA ex-post LMP, RT final LMP).
- **Features:** `PRICE_FEATURES + CAL_FEATURES` (`src/features/node_spread.py`).
- **Model:** `congestion_spread.walk_forward(X, features, first_test="2018-07", end=<month>, loss="squared_error", train_start="2017-01-01")`:
  monthly expanding refits, 2-day outcome gap, 600k-row cap, seed 0.
- **Primary rule:** `pair_positions(pred, 0.8)`, top 20% of |pred| against the trailing threshold of all earlier out-of-sample predictions (from Jul 2018), both directions.
- **Secondary rule:** the same positions, dec-node / inc-hub side only.
- **Comparator (descriptive):** always dec-node / inc-hub.
- **Runner:** `scripts/forward_test_pair_rule.py`. It must first reproduce the registered 2019–2022 predictions exactly (it checks and prints max |diff|).

## Readouts and criteria
- **Readout 1:** 2026-12-01 to 2027-05-31, scored in June 2027. Run alongside the hub rule's registered test (`docs/preregistration.md`), which has the same window.
- **Readout 2:** 2026-12-01 to 2027-11-30, scored in Dec 2027.
- **Primary (readout 1):** gross $/pair-MWh of the primary rule > 0.
  Power: in 2019–2022, 98% of rolling 6-month windows had gross > 0, against about 50% expected with no edge.
- **Secondary (readout 1):** net at the netted base cost ($0.29) > 0; dec-side rule gross > 0.
  Power: in 2019–2022, 65% of 6-month windows cleared $0.29.
- **Readout 2:** primary gross > 0 *and* net at netted base cost > 0. In 2019–2022, 89% of 12-month windows cleared $0.29.
- **Reported regardless:** day-block bootstrap CIs, net at netted stress ($0.99) and un-netted base ($0.79), by month, excluding the 10 best days.
- **Interpretation, fixed in advance:** a pass is consistent with the backcast but not by itself significant over 6 months. A primary fail (gross ≤ 0) over 6 months
  happened in only about 2% of 2019–2022 windows, so it would be strong evidence that the edge has decayed or was a backcast artefact.

## Not allowed before the readouts
Changing nodes, features, model, threshold, costs or windows. Any model improvement is reported separately as exploratory.
