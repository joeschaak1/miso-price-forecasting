"""Notebook 10 setup: Iowa node sample (frozen in data/processed/iowa_nodes.csv) and the structural ceiling check on development data.

Usage: PYTHONPATH=. .venv/bin/python scripts/structural_ceiling_check.py
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from src.features.node_spread import load_panel_long, HUB
import src.models.structural_congestion as sc
t0 = time.time()
PL = {k: v.loc[v.index >= pd.Timestamp("2023-01-01", tz="EST")] for k, v in load_panel_long().items()}
cov = (PL["lmp_da"] - PL["lmp_rt"]).notna().mean()
iowa_all = sorted(c for c in cov.index[cov >= 0.97] if c.split(".")[0] in ("ALTW", "MEC"))
_frozen = sc.P / "iowa_nodes.csv"
if _frozen.exists():
    nodes = pd.read_csv(_frozen, header=None)[0].tolist()
else:
    rng = np.random.default_rng(0); nodes = sorted(rng.choice(iowa_all, 40, replace=False))
    pd.Series(nodes).to_csv(_frozen, index=False, header=False)
print("Iowa nodes with coverage:", len(iowa_all), "-> sampled", len(nodes))
hours = PL["lmp_da"].index
rel = lambda f: f[nodes].sub(f[HUB], axis=0)
mcc_da_rel, mcc_rt_rel = rel(PL["congestion_da"]), rel(PL["congestion_rt"])
r = rel(PL["lmp_da"] - PL["lmp_rt"])
mu_da, mu_rt = sc.load_mu_long("da"), sc.load_mu_long("rt")
mda, mrt = sc.element_mu(mu_da, hours), sc.element_mu(mu_rt, hours)
print("loaded in", round(time.time() - t0), "s; elements DA", mda.shape[1], "RT", mrt.shape[1])
# dev only: fit dSF on 2023-06..2024-05 DA, test on 2024-06..2024-11 with REALISED mu
cut = pd.Timestamp("2024-06-01", tz="EST").tz_convert("UTC"); endd = pd.Timestamp("2024-12-01", tz="EST").tz_convert("UTC")
dsf = sc.fit_dsf(mu_da, mcc_da_rel, cut, 365)
te = (hours >= cut) & (hours < endd)
def r2(y, p): y, p = y.to_numpy().ravel(), p.ravel(); m = np.isfinite(y); return 1 - ((y[m] - p[m]) ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()
for name, M, Y in [("DA rel. congestion", mda, mcc_da_rel), ("RT rel. congestion", mrt, mcc_rt_rel)]:
    els = dsf.index.intersection(M.columns)
    p = M.loc[te, els].to_numpy() @ dsf.loc[els].to_numpy()
    print(f"{name}: out-of-sample R2 with realised mu, all elements = {r2(Y[te], p):.3f}")
els_all = dsf.index.intersection(mda.columns.union(mrt.columns))
dmu = mda.reindex(columns=els_all, fill_value=0) - mrt.reindex(columns=els_all, fill_value=0)
pa = dmu[te].to_numpy() @ dsf.loc[els_all].to_numpy()
print(f"node-hub spread r: R2 from realised dmu, all elements = {r2(r[te], pa):.3f}")
win = (hours >= cut - pd.Timedelta(days=365)) & (hours < cut)
score = dsf.loc[els_all].abs().mean(axis=1) * dmu[win].abs().mean()
for k in (5, 10, 15, 25, 50):
    ek = list(score.nlargest(k).index)
    pk = dmu.loc[te, ek].to_numpy() @ dsf.loc[ek].to_numpy()
    print(f"  top {k:2d} elements (chosen on training window): R2 = {r2(r[te], pk):.3f}")
print(score.nlargest(10).round(3).to_string())
