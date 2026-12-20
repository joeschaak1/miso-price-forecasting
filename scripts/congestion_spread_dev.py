"""Notebook 09 development run (Jan 2023 - Nov 2024): builds features_node_spread.parquet and compares variants.

The node list is frozen in data/processed/node_spread_nodes.csv (selected 2026-12-20 on 2023-26 coverage); data are restricted to
2023-01+ so results match the registered run even though the panel now reaches back to 2017.
Usage: PYTHONPATH=. .venv/bin/python scripts/congestion_spread_dev.py
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from src.features.node_spread import load_panel_long, choose_nodes, node_features, check_no_lookahead, PRICE_FEATURES, CAL_FEATURES
from src.features.wind import asof_forecast
from src.models.wind_power import load_hrrr_points, fleet_with_points, regional_power
from src.models.congestion_spread import walk_forward, pair_positions, pair_pnl, day_bootstrap
from src.backtest.rules import COSTS
from src.data.miso_lmp_hist import PROCESSED
t0 = time.time()
P = {k: v.loc[v.index >= pd.Timestamp("2023-01-01", tz="EST")] for k, v in load_panel_long().items()}
_frozen = PROCESSED / "node_spread_nodes.csv"
nodes = pd.read_csv(_frozen, header=None)[0].tolist() if _frozen.exists() else choose_nodes(P)
print("nodes", len(nodes), pd.Series(nodes).str.split(".").str[0].value_counts().to_dict())
a = asof_forecast(pd.read_parquet(PROCESSED / "wind_forecast_mom_long.parquet"))
W = a.pivot(index="interval_start_utc", columns="region", values="forecast_mw")
wind = pd.DataFrame({"wind_fc_north": W["North"], "wind_fc_miso": W["MISO"]})
wind["avail_wind"] = a[a.region == "MISO"].set_index("interval_start_utc")["issue_time_utc"]
phys = regional_power(load_hrrr_points(), fleet_with_points())
wind["wind_phys_minus_fc_north"] = (phys.North - W["North"]).reindex(wind.index)
X = node_features(P, nodes, wind)
check_no_lookahead(X)
X.to_parquet(PROCESSED / "features_node_spread.parquet")
pd.Series(nodes).to_csv(PROCESSED / "node_spread_nodes.csv", index=False, header=False)
print("rows", len(X), "built in", round(time.time() - t0), "s")

DEV_END = pd.Timestamp("2024-12-01", tz="EST")
Xd = X[X.index.get_level_values(0) < DEV_END]
WIND = ["wind_fc_north", "wind_fc_miso", "wind_phys_minus_fc_north"]
cost = {k: COSTS[k].inc + COSTS[k].dec for k in ("base", "stress")}
print("pair cost", cost)
res = {}
for name, feats in [("price+cal", PRICE_FEATURES + CAL_FEATURES), ("price+cal+wind", PRICE_FEATURES + CAL_FEATURES + WIND)]:
    t1 = time.time(); pred = walk_forward(Xd, feats, "2023-07", "2024-11"); res[name] = pred
    print(f"{name}: fitted in {time.time() - t1:.0f}s")
res["naive mean7"] = Xd.loc[res["price+cal"].index, "r_mean7_d2"].rename("pred")
y = Xd.target
for name, pred in res.items():
    ok = pred.notna() & y.reindex(pred.index).notna()
    p = pred[ok]; yy = y.reindex(p.index)
    sp = p.groupby(level=1).apply(lambda s: s.rank().corr(yy.loc[s.index].rank())).median()
    print(f"\n=== {name}: median per-node Spearman(pred, r) = {sp:+.3f}; sign hit rate = {(np.sign(p) == np.sign(yy)).mean():.3f}")
    for pct in (0.8, 0.9, 0.95):
        pos = pair_positions(p, pct)
        for sc in ("base", "stress"):
            df = pair_pnl(pos, yy, cost[sc]); df = df[df.pos != 0]
            if sc == "base":
                g = day_bootstrap(df, "gross")
                print(f"  top {1-pct:.0%}: gross ${g['per_mwh']:+.2f}/pair-MWh [{g['ci95'][0]:+.2f},{g['ci95'][1]:+.2f}] P<=0 {g['p_le_0']:.2f}  MWh {g['mwh']:,.0f}  excl best10 ${g['excl_best10']:+,.0f}", end="")
            b = day_bootstrap(df, "net")
            print(f" | net {sc} ${b['per_mwh']:+.2f}", end="")
        print()
pd.concat(res, axis=1).to_parquet(PROCESSED / "node_spread_dev_preds.parquet")
