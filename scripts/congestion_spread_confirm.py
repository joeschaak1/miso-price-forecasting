"""Notebook 09 pre-registered confirmation (docs/preregistration_congestion_spread.md); writes node_spread_preds.parquet.

Usage: PYTHONPATH=. .venv/bin/python scripts/congestion_spread_confirm.py   (after scripts/congestion_spread_dev.py)
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import src.models.congestion_spread as cs
from src.features.node_spread import PRICE_FEATURES, CAL_FEATURES
from src.backtest.rules import COSTS
from src.data.miso_lmp_hist import PROCESSED
X = pd.read_parquet(PROCESSED / "features_node_spread.parquet")
feats = PRICE_FEATURES + CAL_FEATURES + ["wind_fc_north", "wind_fc_miso", "wind_phys_minus_fc_north"]
pred = cs.walk_forward(X, feats, "2023-07", "2026-11", loss="squared_error", train_start="2023-01-01")
pred.to_frame().to_parquet(PROCESSED / "node_spread_preds.parquet")
y = X.target
t = pred.index.get_level_values(0)
CONF = t >= pd.Timestamp("2024-12-01", tz="EST")
DEV = ~CONF
for label, mask in [("DEV (check: should reproduce development)", DEV), ("CONFIRMATION Dec 2024 - Nov 2026", CONF)]:
    print(f"\n##### {label}")
    for pct in (0.8, 0.9, 0.95):
        pos = cs.pair_positions(pred, pct)
        out = []
        for sc in ("base", "stress"):
            df = cs.pair_pnl(pos, y, COSTS[sc].inc + COSTS[sc].dec)[mask]; df = df[df.pos != 0]
            if sc == "base":
                g = cs.day_bootstrap(df, "gross")
                out.append(f"gross ${g['per_mwh']:+.2f} [{g['ci95'][0]:+.2f},{g['ci95'][1]:+.2f}] P<=0 {g['p_le_0']:.3f} MWh {g['mwh']:,.0f} excl10 ${g['excl_best10']:+,.0f}")
            n = cs.day_bootstrap(df, "net"); out.append(f"net {sc} ${n['per_mwh']:+.2f} (P<=0 {n['p_le_0']:.2f}, total ${n['total']:+,.0f})")
        print(f"  top {1-pct:.0%}{' (PRIMARY)' if pct == 0.8 else ''}: " + " | ".join(out))
pos = cs.pair_positions(pred, 0.8)
df = cs.pair_pnl(pos, y, COSTS["base"].inc + COSTS["base"].dec)[CONF]; df = df[df.pos != 0]
tt = df.index.get_level_values(0).tz_convert("EST")
q = pd.Series(tt.year.astype(str) + "Q" + tt.quarter.astype(str), index=df.index)
print("\nby quarter (primary):\n", df.groupby(q.to_numpy()).apply(lambda x: pd.Series({"gross/MWh": x.gross.sum() / x.pos.abs().sum(), "net base/MWh": x.net.sum() / x.pos.abs().sum(), "MWh": x.pos.abs().sum()})).round(2).to_string())
area = df.index.get_level_values(1).str.split(".").str[0]
print("\nby area (primary):\n", df.groupby(area).apply(lambda x: pd.Series({"gross/MWh": x.gross.sum() / x.pos.abs().sum(), "MWh": x.pos.abs().sum()})).round(2).to_string())
print("\nlong (inc node) vs short legs:", df.groupby(np.sign(df.pos)).apply(lambda x: x.gross.sum() / x.pos.abs().sum()).round(2).to_dict())
