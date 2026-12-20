"""Pre-registered backcast (docs/preregistration_backcast_2019_2022.md). Run once.

Usage: PYTHONPATH=. .venv/bin/python scripts/backcast_2019_2022.py
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import src.models.congestion_spread as cs
from src.features.node_spread import PRICE_FEATURES, CAL_FEATURES
from src.backtest.rules import PAIR_COSTS_NETTED, COSTS
from src.data.miso_lmp_hist import PROCESSED
X = pd.read_parquet(PROCESSED / "features_node_spread_long.parquet")
X = X[X.index.get_level_values(0) < pd.Timestamp("2023-01-01", tz="EST")]
pred = cs.walk_forward(X, PRICE_FEATURES + CAL_FEATURES, "2018-07", "2022-12", loss="squared_error", train_start="2017-01-01")
pred.to_frame().to_parquet(PROCESSED / "backcast_2019_2022_preds.parquet")
y = X.target.reindex(pred.index)
t = pred.index.get_level_values(0)
TEST = t >= pd.Timestamp("2019-01-01", tz="EST")
est = t.tz_convert("EST")
URI = (est >= pd.Timestamp("2021-02-01", tz="EST")) & (est < pd.Timestamp("2021-03-01", tz="EST"))
pos = cs.pair_positions(pred, 0.8)
rules = {"PRIMARY top 20% both sides": pos, "SECONDARY dec side only": pos.where(pos < 0, 0.0),
         "always dec node / inc hub": pd.Series(-1.0, index=pred.index),
         "dec when 28d median r<0": pd.Series(np.where(X.r_med28_d2.reindex(pred.index) < 0, -1.0, 0.0), index=pred.index)}
costs = {"netted base 0.29": PAIR_COSTS_NETTED["base"], "netted stress 0.99": PAIR_COSTS_NETTED["stress"],
         "un-netted base 0.79": COSTS["base"].inc + COSTS["base"].dec}
for name, p in rules.items():
    for lab, mask in [("2019-2022", TEST), ("2019-2022 excl. Feb 2021", TEST & ~URI)]:
        df = cs.pair_pnl(p, y, 0.0)[mask]; df = df[df.pos != 0]
        g = cs.day_bootstrap(df, "gross")
        line = f"{name:28s} {lab:26s} gross ${g['per_mwh']:+.2f} [{g['ci95'][0]:+.2f},{g['ci95'][1]:+.2f}] P<=0 {g['p_le_0']:.3f} MWh {g['mwh']:,.0f} excl10 ${g['excl_best10']:+,.0f} |"
        for cl, c in costs.items():
            d2 = cs.pair_pnl(p, y, c)[mask]; d2 = d2[d2.pos != 0]; n = cs.day_bootstrap(d2, "net")
            line += f" net {cl}: ${n['per_mwh']:+.2f} (P<=0 {n['p_le_0']:.2f})"
        print(line, flush=True)
df = cs.pair_pnl(pos, y, 0.0)[TEST]; df = df[df.pos != 0]
yr = df.index.get_level_values(0).tz_convert("EST").year
print("\nprimary by year:", df.groupby(yr).apply(lambda x: round(x.gross.sum() / x.pos.abs().sum(), 2)).to_dict())
dd = df[df.pos < 0]; yr2 = dd.index.get_level_values(0).tz_convert("EST").year
print("dec-only by year:", dd.groupby(yr2).apply(lambda x: round(x.gross.sum() / x.pos.abs().sum(), 2)).to_dict())
