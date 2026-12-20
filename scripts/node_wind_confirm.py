"""Pre-registered node-wind confirmation test (docs/preregistration_node_wind.md); writes data/processed/node_wind_confirm_K{10,20,50}.parquet for notebook 08.

Usage: PYTHONPATH=. .venv/bin/python scripts/node_wind_confirm.py
"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from src.models.wind_power import load_hrrr_points, fleet_with_points, regional_power
from src.features.wind import wind_panel
from src.models.wind_signal import load_node_spread_long, walk_forward_long_short, day_bootstrap
from src.backtest.rules import COSTS
from src.data.miso_lmp_hist import PROCESSED

phys = regional_power(load_hrrr_points(), fleet_with_points())
W = wind_panel("_long")
LS, CS = load_node_spread_long()
idx = phys.index.intersection(W.index[W.fc_North.notna()]).intersection(LS.index)
idx = idx[(idx >= pd.Timestamp("2023-01-01", tz="EST")) & (idx < pd.Timestamp("2026-12-01", tz="EST"))]
LS = LS.loc[idx]; LS = LS.loc[:, LS.notna().mean() >= 0.95].fillna(0)
d = (phys.North - W.fc_North).loc[idx]
e = (W.rt_gen_mw_North - W.fc_North).reindex(idx)
est = idx.tz_convert("EST")
months = pd.Index(est.year * 100 + est.month)
print(f"hours {len(idx):,}  days {est.normalize().nunique()}  nodes {LS.shape[1]}  months {months.nunique()} ({months.min()}..{months.max()})")
PILOT = {202501, 202504, 202507}
res = {}
for K in [20, 10, 50]:
    h = walk_forward_long_short(LS, d, months, COSTS["base"], K=K)
    h["net_stress"] = h.gross - np.where(h.pos > 0, COSTS["stress"].inc, np.where(h.pos < 0, COSTS["stress"].dec, 0))
    conf = h[(~h.month.isin(PILOT)) & (h.month >= 202304)]
    res[K] = conf
    print(f"\n=== K={K}{'  (PRIMARY)' if K == 20 else ''}: confirmation sample, {conf.month.nunique()} months")
    for col in ["gross", "net", "net_stress"]:
        b = day_bootstrap(conf, col)
        print(f"  {col:10s} ${b['per_mwh']:+.2f}/MWh  total ${b['total']:+,.0f}  CI [{b['ci95'][0]:+.2f},{b['ci95'][1]:+.2f}]  P(<=0)={b['p_le_0']:.3f}  excl best10 ${b['excl_best10']:+,.0f}")
    pilot = h[h.month.isin(PILOT)]
    print(f"  (pilot months, same walk-forward, for reference: gross ${pilot.gross.sum() / np.abs(pilot.pos).sum():+.2f}/MWh)")
c = res[20]
yr = c.index.tz_convert("EST").year; season = c.index.tz_convert("EST").month.map(lambda m: "DJF" if m in (12, 1, 2) else "MAM" if m < 6 else "JJA" if m < 9 else "SON")
g = lambda grp: c.groupby(grp).apply(lambda x: pd.Series({"gross $/MWh": x.gross.sum() / np.abs(x.pos).sum(), "net base $/MWh": x.net.sum() / np.abs(x.pos).sum(), "MWh": np.abs(x.pos).sum()}))
print("\nby year (K=20)\n", g(yr).round(2)); print("\nby season (K=20)\n", g(season).round(2))
print("\nby month gross (K=20)\n", (c.groupby("month").gross.sum() / c.groupby("month").pos.apply(lambda p: np.abs(p).sum())).round(2).to_string())
# ceiling: same nodes/terciles logic with realised miss where available
ok = e.notna()
he = walk_forward_long_short(LS[ok], e[ok], months[ok.to_numpy()], COSTS["base"], K=20)
he = he[~he.month.isin(PILOT) & (he.month >= 202304)]
print(f"\nceiling (realised miss, K=20, through 2025): gross ${he.gross.sum() / np.abs(he.pos).sum():+.2f}/MWh")
for K, h in res.items(): h.to_parquet(PROCESSED / f"node_wind_confirm_K{K}.parquet")
