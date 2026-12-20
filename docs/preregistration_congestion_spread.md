# Pre-registration: node-minus-hub congestion-spread trades

**Registered 2026-12-20, before any outcome from the confirmation period (Dec 2024 – Nov 2026) was scored for this target.**
Disclosure: Dec 2024 – Nov 2026 node congestion was used earlier in the project (shift-factor fits; notebook 08's wind correlations), but never for
this target, these features or this rule.

## Trade
Inc 1 MW at node n and dec 1 MW at MINN.HUB, or the reverse. P&L per MWh pair = r = (DA−RT)_node − (DA−RT)_hub. The energy component cancels, leaving
the congestion and loss spread differences. Cost per pair = inc + dec cost (`rules.COSTS`): base $0.79, stress $3.49. No RSG netting across the legs is assumed.

## Development (2023-01 – 2024-11; walk-forward tests Jul 2023 – Nov 2024)
- Nodes: `features.node_spread.choose_nodes` (seed 0), a fixed stratified sample of 60 Upper-Midwest nodes with ≥ 97% coverage, chosen on data coverage only.
  The list is in `data/processed/node_spread_nodes.csv`.
- Tried, all reported: (1) median model, price + calendar features; (2) median model + wind; (3) naive same-hour 7-day mean; (4) squared-error model
  + wind; (5) squared-error model with target clipped at ±$100. Each at top 20% / 10% / 5% thresholds.
- Best: (4) at top 20%. Gross +$0.97/pair-MWh, 95% CI [+0.20, +1.80], P(≤0) = 0.01; net base +$0.18. Because this was selected from 15 combinations,
  it is expected to be optimistic.

## Frozen specification
- **Features:** `PRICE_FEATURES + CAL_FEATURES + [wind_fc_north, wind_fc_miso, wind_phys_minus_fc_north]` (`features/node_spread.py`).
- **Model:** `models.congestion_spread.walk_forward(..., loss="squared_error")`, pooled across nodes, monthly expanding refits from 2023-01, 2-day
  outcome gap, max 600k training rows, seed 0.
- **Rule:** `pair_positions(pred, pct=0.8)`, trading when |pred| exceeds the trailing 80th percentile of earlier out-of-sample |pred| (OOS predictions start Jul 2023),
  in the direction of sign(pred).
- **Confirmation sample:** all hours Dec 2024 – Nov 2026.

## Criteria
- **Primary:** gross $/pair-MWh > 0 with day-block bootstrap P(≤0) < 0.05.
- **Secondary:** net > 0 at base costs; net > 0 at stress costs. (Stress is expected to fail: the development gross was below $3.49.)
- **Reported regardless:** by quarter, excluding the 10 best days, by node area, and top 10% / 5% thresholds (descriptive).

## Result (2026-12-20; confirmation run once, as specified)
- **Primary: PASS (narrowly).** Gross +$0.97/pair-MWh over Dec 2024 – Nov 2026 (172,834 pair-MWh), one-sided P(≤0) = 0.025, two-sided 95% CI [−0.01, +2.09].
- **Secondary:** net at base costs +$0.18 (P(≤0) = 0.37, not established). Net at stress −$2.52 (FAIL).
- **Descriptive:** excluding the 10 best days, gross is negative. 22 Jun 2025 alone is 33% of gross. ALTW/MEC nodes are about $1.6–1.7 gross; OTP/MDU/MP are below $0.5.
  Top 10% gives +$1.37 and top 5% +$1.86 gross. With IMM-year RSG costs, net is +$0.40 (P(≤0) = 0.23); at 3× RSG, −$0.17.
- Details: `notebooks/09_congestion_spread.ipynb`.
