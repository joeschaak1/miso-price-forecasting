"""Development run for notebook 10: structural vs reduced-form walk-forward on 40 Iowa nodes.

Usage: PYTHONPATH=. .venv/bin/python scripts/structural_dev_run.py 2024-11 dev
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time, json, sys
from src.features.node_spread import load_panel_long, node_features, check_no_lookahead, HUB, PRICE_FEATURES, CAL_FEATURES
from src.features.wind import asof_forecast
from src.models.wind_power import load_hrrr_points, fleet_with_points, regional_power
import src.models.structural_congestion as sc
import src.models.congestion_spread as cs
from src.backtest.rules import COSTS
END = sys.argv[1] if len(sys.argv) > 1 else "2024-11"
OUT = sys.argv[2] if len(sys.argv) > 2 else "dev"
t0 = time.time()
PL = {k: v.loc[v.index >= pd.Timestamp("2023-01-01", tz="EST")] for k, v in load_panel_long().items()}; hours = PL["lmp_da"].index
nodes = pd.read_csv(sc.P / "iowa_nodes.csv", header=None)[0].tolist()
rel = lambda f: f[nodes].sub(f[HUB], axis=0)
mcc_da_rel = rel(PL["congestion_da"])
mu_da, mu_rt = sc.load_mu_long("da"), sc.load_mu_long("rt")
mda, mrt = sc.element_mu(mu_da, hours), sc.element_mu(mu_rt, hours)
a = asof_forecast(pd.read_parquet(sc.P / "wind_forecast_mom_long.parquet"))
W = a.pivot(index="interval_start_utc", columns="region", values="forecast_mw")
fleet = fleet_with_points(); pts = load_hrrr_points()
phys = regional_power(pts, fleet); phys_ia = regional_power(pts, fleet[fleet.state == "IA"])["MISO"]
wind = pd.DataFrame({"wind_fc_north": W["North"], "wind_fc_miso": W["MISO"]})
wind["avail_wind"] = a[a.region == "MISO"].set_index("interval_start_utc")["issue_time_utc"]
wind["wind_phys_minus_fc_north"] = (phys.North - W["North"]).reindex(wind.index)
wind["wind_phys_ia"] = phys_ia.reindex(wind.index)
WCOLS = ("wind_fc_north", "wind_fc_miso", "wind_phys_minus_fc_north", "wind_phys_ia")
# look-ahead check on element features (one month's elements suffice to test the timing logic)
F = sc.element_features(mda.iloc[:, :3], mrt.reindex(columns=mda.columns[:3], fill_value=0), list(mda.columns[:3]), wind)
from src.features.node_spread import check_no_lookahead as chk; chk(F)
print("loaded", round(time.time() - t0), "s")
res = {}
for n_el in (15, 25):
    t1 = time.time()
    rh, diag = sc.walk_forward_structural(mu_da, mda, mrt, mcc_da_rel, wind, "2023-07", END, n_elements=n_el, wind_cols=WCOLS)
    res[f"structural top{n_el}"] = rh.stack().rename("pred")
    print(f"structural top{n_el}: {time.time() - t1:.0f}s")
    json.dump(diag, open(f"data/processed/structural_{OUT}_elements{n_el}.json", "w"))
# reduced-form benchmark on the same nodes (notebook 09 model)
Xn = node_features(PL, nodes, wind); check_no_lookahead(Xn)
feats = PRICE_FEATURES + CAL_FEATURES + ["wind_fc_north", "wind_fc_miso", "wind_phys_minus_fc_north"]
Xd = Xn[Xn.index.get_level_values(0) < pd.Timestamp(pd.Period(END, "M").end_time.normalize() + pd.Timedelta(days=1), tz="EST")]
res["reduced-form (nb09 model)"] = cs.walk_forward(Xd, feats, "2023-07", END, loss="squared_error")
# hybrid: structural prediction as an extra feature of the reduced-form model
sp25 = res["structural top25"]; sp25.index.names = ["interval_start_utc", "node"]
Xh = Xd.join(sp25.rename("struct_pred"))
res["hybrid (nb09 + structural feature)"] = cs.walk_forward(Xh[Xh.struct_pred.notna()], feats + ["struct_pred"], "2024-01", END, loss="squared_error")
y = Xn.target
P = pd.concat({k: v.rename_axis(["interval_start_utc", "node"]) for k, v in res.items()}, axis=1)
P.to_parquet(f"data/processed/structural_{OUT}_preds.parquet")
common = P.dropna().index
print(f"\nscored on common rows: {len(common):,} ({common.get_level_values(0).min():%Y-%m} .. {common.get_level_values(0).max():%Y-%m})")
cost = COSTS["base"].inc + COSTS["base"].dec
for k in P.columns:
    p = P.loc[common, k]; yy = y.reindex(common)
    r2 = 1 - ((yy - p) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    line = f"{k:36s} R2 {r2:+.4f} Spearman {p.rank().corr(yy.rank()):+.3f} |"
    for pct in (0.8, 0.9):
        df = cs.pair_pnl(cs.pair_positions(p, pct), yy, cost); df = df[df.pos != 0]
        g = cs.day_bootstrap(df, "gross")
        line += f" top{1-pct:.0%}: ${g['per_mwh']:+.2f} [{g['ci95'][0]:+.2f},{g['ci95'][1]:+.2f}] P<=0 {g['p_le_0']:.2f} excl10 ${g['excl_best10']:+,.0f} |"
    print(line)
