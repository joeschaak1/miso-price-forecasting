# Pre-registration: held-out backcast of the node-minus-hub rule, 2019–2022

**Registered 2026-12-20, before any 2019–2022 node-level outcome was examined.** The node prices for 2017–2022 were downloaded the same day.
Before this registration they were used only for a coverage check (which nodes have data) and to build feature tables, with no outcome statistics.

## Why
Every month from Jan 2023 to Nov 2026 has been used for development or confirmation. The years 2019–2022 are the only untouched node-level data.
This is a backcast: the rules below were designed on 2023–2026 and are tested on earlier years. That is legitimate, because none of the design choices used
2019–2022, but the market differed then (lower spreads, different network, pre-2022 gas prices).

## Universe and data
- **Nodes:** the 46 of notebook 09's 60 nodes with ≥ 95% DA−RT coverage in both 2017–2022 and 2023–2026 (`data/processed/node_spread_nodes_long.csv`).
  The list was chosen on coverage only.
- **Pair:** inc at node / dec at MINN.HUB, or the reverse. Target r = (DA−RT)_node − (DA−RT)_hub.
- **Features:** `PRICE_FEATURES + CAL_FEATURES` (`src/features/node_spread.py`). There are no wind features: MISO's forecast archive starts in 2023.

## Frozen models and rules
- **Model:** `congestion_spread.walk_forward(X, PRICE_FEATURES + CAL_FEATURES, first_test="2018-07", end="2022-12", loss="squared_error",
  train_start="2017-01-01")`. Monthly expanding refits, 2-day gap, 600k-row cap, seed 0. Predictions from Jul–Dec 2018 serve only to warm up the threshold.
  This is model "A" of the 2023–2026 design comparison (`scripts/tail_design_run.py`), the best of four variants there. Tail features and tail classifiers
  did worse and are not carried forward.
- **Primary rule:** `pair_positions(pred, 0.8)` (top 20% of |pred|, both directions), i.e. notebook 09's rule.
- **Secondary rule (a hypothesis from 2023–2026 and notebook 09):** the same positions restricted to the **dec-node / inc-hub side** (pos < 0).
- **Comparators (descriptive):** always dec-node / inc-hub; dec when the node's 28-day median r < 0.

## Test sample and criteria
- Hours Jan 2019 – Dec 2022.
- **Primary:** gross $/pair-MWh of the primary rule > 0, with day-block bootstrap P(≤0) < 0.05.
- **Secondary:** (a) the primary rule's net at netted base cost ($0.29) > 0; (b) the dec-only rule's gross > 0 with P(≤0) < 0.05.
- **Reported regardless:** net at un-netted base ($0.79) and netted stress ($0.99); by year; excluding the 10 best days; February 2021 (Winter Storm Uri) in and out.

## Result (2026-12-20; run once, as specified)
- **Primary: PASS.** Top 20%, both sides: gross **+$0.48/pair-MWh**, 95% CI [+0.18, +0.81], P(≤0) = 0.002, over 506k pair-MWh. Positive every year
  (2019 +0.53, 2020 +0.36, 2021 +0.39, 2022 +0.65). Excluding the 10 best days: +$100k. Excluding Feb 2021: unchanged (+$0.48).
- **Secondary (a): not established.** Net at netted base cost +$0.19 (P(≤0) = 0.12). Netted stress −$0.51; un-netted base −$0.31.
- **Secondary (b): PASS.** Dec side only: gross +$0.73, P(≤0) = 0.003; net at netted base +$0.44 (P(≤0) = 0.06); un-netted base −$0.06.
  Uneven: 2022 +$1.74, 2020 −$0.07.
- **Comparators:** always dec +$0.18 gross (P = 0.05); dec when 28-day median r < 0: +$0.36 (P = 0.001).
- Details: `notebooks/11_pair_rule_backcast.ipynb`.
