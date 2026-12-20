"""Forward test of the node-minus-hub pair rule (docs/preregistration_forward_pair_rule.md).

In June 2027 (after MISO posts May 2027 final RT prices), run:
    .venv/bin/python -m src.data.miso_lmp_hist --panel --start 2026-12 --end 2027-05
    PYTHONPATH=. .venv/bin/python scripts/build_node_features_long.py
    PYTHONPATH=. .venv/bin/python scripts/forward_test_pair_rule.py --end 2027-05
and again after Nov 2027 with --end 2027-11 for the 12-month readout.

--dry-run (any --end): regenerate predictions and check they reproduce the registered 2019-2022 backcast exactly, without scoring the forward window.
"""
import argparse, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import src.models.congestion_spread as cs
from src.features.node_spread import PRICE_FEATURES, CAL_FEATURES
from src.backtest.rules import PAIR_COSTS_NETTED, COSTS
from src.data.miso_lmp_hist import PROCESSED

FWD_START = "2026-12-01"

ap = argparse.ArgumentParser()
ap.add_argument("--end", required=True, help="last month to predict, e.g. 2027-05")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

X = pd.read_parquet(PROCESSED / "features_node_spread_long.parquet")
pred = cs.walk_forward(X, PRICE_FEATURES + CAL_FEATURES, "2018-07", args.end, loss="squared_error", train_start="2017-01-01")
pred.to_frame().to_parquet(PROCESSED / f"forward_pair_preds_to_{args.end}.parquet")

reg = pd.read_parquet(PROCESSED / "backcast_2019_2022_preds.parquet")["pred"]
common = reg.index.intersection(pred.index)
print(f"reproduction check vs registered backcast: {len(common):,} rows, max |diff| = {np.abs(reg[common] - pred[common]).max():.2e}")
if args.dry_run:
    raise SystemExit(0)

y = X.target.reindex(pred.index)
t = pred.index.get_level_values(0)
FWD = t >= pd.Timestamp(FWD_START, tz="EST")
assert FWD.any(), "no forward hours predicted: download and rebuild features first"
pos = cs.pair_positions(pred, 0.8)
rules = {"PRIMARY: top 20%, both sides": pos, "SECONDARY: top 20%, dec side only": pos.where(pos < 0, 0.0),
         "comparator: always dec node / inc hub": pd.Series(-1.0, index=pred.index)}
costs = {"netted base": PAIR_COSTS_NETTED["base"], "netted stress": PAIR_COSTS_NETTED["stress"],
         "un-netted base": COSTS["base"].inc + COSTS["base"].dec}
for name, p in rules.items():
    df = cs.pair_pnl(p, y, 0.0)[FWD]; df = df[df.pos != 0]
    g = cs.day_bootstrap(df, "gross")
    line = (f"{name:40s} gross ${g['per_mwh']:+.2f} [{g['ci95'][0]:+.2f},{g['ci95'][1]:+.2f}] P<=0 {g['p_le_0']:.3f} "
            f"MWh {g['mwh']:,.0f} days {g['days']} excl10 ${g['excl_best10']:+,.0f} |")
    for cl, c in costs.items():
        d2 = cs.pair_pnl(p, y, c)[FWD]; d2 = d2[d2.pos != 0]
        line += f" net {cl} ${cs.day_bootstrap(d2, 'net')['per_mwh']:+.2f}"
    print(line)
df = cs.pair_pnl(pos, y, 0.0)[FWD]; df = df[df.pos != 0]
mo = df.index.get_level_values(0).tz_convert("EST").tz_localize(None).to_period("M")
print("primary gross by month:", (df.groupby(mo).gross.sum() / df.groupby(mo).pos.apply(lambda s: s.abs().sum())).round(2).to_dict())
