"""Structural forecast of Iowa node-minus-hub congestion spreads through a few key constraints (notebook 10).

Physics (MISO sign convention, src/models/shift_factors.py): MCC[n,t] = sum_k SF[n,k] mu[k,t], with mu <= 0.
For the pair "node n minus MINN.HUB", with dSF[n,k] = SF[n,k] - SF[hub,k]:

    r[n,t] = (MCC_DA - MCC_RT)[n,t] - (MCC_DA - MCC_RT)[hub,t]  (+ small loss terms)
           = sum_k dSF[n,k] * (mu_DA[k,t] - mu_RT[k,t])

So forecasting r for many nodes reduces to forecasting dmu[k,t] = mu_DA - mu_RT for the few constraints k that matter
for those nodes, then mapping through dSF. Each month m (walk-forward, using data before m minus a 2-day gap):
  1. fit dSF for the nodes on DA data of the trailing `sf_days` (ridge, 'hier' keying from shift_factors),
  2. aggregate constraints to monitored elements; rank elements by importance for the nodes'
     congestion spread over the trailing window, mean_n |dSF[n,e]| x mean_t |dmu[e,t]|, and keep the top `n_elements`,
  3. forecast dmu[e,t] for month m with one pooled gradient-boosting model over elements (features known at decision time),
  4. predict r_hat[n,t] = sum_e dSF[n,e] * dmu_hat[e,t].
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.backtest.rules import decision_times
from src.models import shift_factors as sfm

P = sfm.P
MISO_TZ = "EST"


def element_map_long() -> pd.Series:
    dim = pd.read_parquet(P / "constraint_dim_long.parquet").set_index("constraint_id")
    b = sfm._norm(dim["branch_name"])
    return ("EL:" + b.where(b != "", sfm._norm(dim["constraint_name"]))).rename("element")


def load_mu_long(market: str) -> pd.DataFrame:
    """Long table (interval_start_utc, key, element, mu) from constraints_*_hourly_long (no RDT/PBC terms)."""
    f = {"da": "constraints_da_hourly_long", "rt": "constraints_rt_hourly_long"}[market]
    d = pd.read_parquet(P / f"{f}.parquet", columns=["interval_start_utc", "constraint_id", "shadow_price"]).rename(columns={"shadow_price": "mu"})
    d["key"] = "ID:" + d["constraint_id"].astype(str)
    d = d.join(element_map_long(), on="constraint_id")
    d["element"] = d["element"].fillna(d["key"])
    return d


def element_mu(mu: pd.DataFrame, hours: pd.DatetimeIndex) -> pd.DataFrame:
    """Hourly shadow price summed by monitored element (hours x elements; 0 when not binding)."""
    w = mu.pivot_table(index="interval_start_utc", columns="element", values="mu", aggfunc="sum")
    return w.reindex(hours).fillna(0.0)


def fit_dsf(mu_da: pd.DataFrame, mcc_da_rel: pd.DataFrame, end: pd.Timestamp, days: int = 182) -> pd.DataFrame:
    """dSF per element (rows) x node (columns), fitted on DA hours in [end - days, end) with the 'hier' ridge of
    shift_factors (30-day half-life weights). Only the element coefficients are returned: forecasts are made per element,
    so per-ID deviations are not used."""
    hours = mcc_da_rel.index[(mcc_da_rel.index >= end - pd.Timedelta(days=days)) & (mcc_da_rel.index < end)]
    m = mu_da[mu_da["interval_start_utc"].isin(hours)]
    d = sfm.build_design(m, hours, "hier", element_penalty=0.3)
    w = 0.5 ** (np.asarray((end - hours) / pd.Timedelta(days=1)) / 30)
    Y = mcc_da_rel.loc[hours].fillna(0.0).to_numpy(dtype=float)
    B = sfm.fit_ridge(d.X, Y, 10_000, d.penalty_scale, w)
    # effective SF per constraint ID = element coef + ID delta; element SF = |mu|-weighted mean over its IDs in the window
    eff = sfm.effective_sf(d, B, m)
    wts = m.assign(a=m["mu"].abs()).groupby("key").agg(a=("a", "sum"), element=("element", "first"))
    wts = wts[wts.index.isin(eff.index)]
    num = eff.loc[wts.index].mul(wts["a"], axis=0).groupby(wts["element"]).sum()
    out = num.div(wts.groupby("element")["a"].sum(), axis=0)
    out.columns = mcc_da_rel.columns
    return out


def element_features(mu_da_el: pd.DataFrame, mu_rt_el: pd.DataFrame, elements: list[str], wind: pd.DataFrame) -> pd.DataFrame:
    """Long (hour x element) features known at the decision time for operating day D, plus target dmu = mu_DA - mu_RT."""
    idx = mu_da_el.index
    da, rt = mu_da_el[elements], mu_rt_el[elements]
    dmu = da - rt
    lag = lambda f, h: f.shift(h, freq="h").reindex(idx)
    mean_lags = lambda f, ks: sum(lag(f, 24 * k) for k in ks) / len(list(ks))
    feats = {
        "da_d1": lag(da, 24), "rt_d2": lag(rt, 48), "dmu_d2": lag(dmu, 48),
        "da_mean7_d1": mean_lags(da, range(1, 8)), "rt_mean7_d2": mean_lags(rt, range(2, 9)),
        "dmu_mean7_d2": mean_lags(dmu, range(2, 9)),
        "da_bindfreq7_d1": mean_lags((da != 0).astype(float), range(1, 8)),
        "rt_bindfreq7_d2": mean_lags((rt != 0).astype(float), range(2, 9)),
    }
    est = idx.tz_convert(MISO_TZ)
    day = est.normalize().tz_localize(None)
    for name, f, k in [("da_dmin_d1", da, 1), ("rt_dmin_d2", rt, 2)]:
        dm = f.groupby(day).min()
        feats[name] = dm.reindex(day - pd.Timedelta(days=k)).set_axis(idx)
    long = pd.concat({k: v.stack(future_stack=True) for k, v in feats.items()}, axis=1)
    long.index.names = ["interval_start_utc", "element"]
    long["target"] = dmu.stack(future_stack=True)
    t = long.index.get_level_values(0)
    te = t.tz_convert(MISO_TZ)
    long["he"], long["month"], long["dow"] = te.hour + 1, te.month, te.dayofweek
    w = wind.reindex(t)
    for c in wind.columns:
        long[c] = w[c].to_numpy()
    long["avail_da_d1"] = (te.normalize() - pd.Timedelta(days=2) + pd.Timedelta(hours=17)).tz_convert("UTC")
    long["avail_rt_d2"] = (te.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=1)).tz_convert("UTC")
    long["decision_utc"] = decision_times(pd.Series(t)).to_numpy()
    return long


EL_FEATURES = ["da_d1", "rt_d2", "dmu_d2", "da_mean7_d1", "rt_mean7_d2", "dmu_mean7_d2", "da_bindfreq7_d1", "rt_bindfreq7_d2",
               "da_dmin_d1", "rt_dmin_d2", "he", "month", "dow"]


def walk_forward_structural(mu_da: pd.DataFrame, mu_da_el: pd.DataFrame, mu_rt_el: pd.DataFrame, mcc_da_rel: pd.DataFrame,
                            wind: pd.DataFrame, first_test: str, end: str, n_elements: int = 15, sf_days: int = 182,
                            wind_cols: tuple = (), seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Monthly walk-forward. Returns (r_hat: hours x nodes for the test months, diagnostics per month)."""
    hours = mcc_da_rel.index
    est_month = hours.tz_convert(MISO_TZ).tz_localize(None).to_period("M")
    out, diag = [], {}
    for m in pd.period_range(first_test, end, freq="M"):
        te = est_month == m
        if not te.any():
            continue
        cutoff = pd.Timestamp(m.start_time).tz_localize(MISO_TZ).tz_convert("UTC") - pd.Timedelta(days=2)
        dsf = fit_dsf(mu_da, mcc_da_rel, cutoff, sf_days)
        win = (hours >= cutoff - pd.Timedelta(days=sf_days)) & (hours < cutoff)
        cand = dsf.index.intersection(mu_da_el.columns.union(mu_rt_el.columns))
        dmu_win = (mu_da_el.reindex(columns=cand, fill_value=0) - mu_rt_el.reindex(columns=cand, fill_value=0))[win]
        score = dsf.loc[cand].abs().mean(axis=1) * dmu_win.abs().mean()
        els = list(score.nlargest(n_elements).index)
        F = element_features(mu_da_el.reindex(columns=els, fill_value=0), mu_rt_el.reindex(columns=els, fill_value=0), els, wind)
        F["el_code"] = pd.Categorical(F.index.get_level_values(1), categories=els).codes
        feats = EL_FEATURES + list(wind_cols) + ["el_code"]
        t = F.index.get_level_values(0)
        tr = (t < cutoff) & (t >= cutoff - pd.Timedelta(days=365)) & F.target.notna().to_numpy()
        mdl = HistGradientBoostingRegressor(loss="squared_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                            min_samples_leaf=100, l2_regularization=1.0,
                                            categorical_features=[feats.index("el_code")], random_state=seed)
        mdl.fit(F.loc[tr, feats], F.loc[tr, "target"])
        tem = np.isin(t, hours[te])
        dmu_hat = pd.Series(mdl.predict(F.loc[tem, feats]), index=F.index[tem]).unstack("element").reindex(columns=els).fillna(0.0)
        r_hat = dmu_hat.to_numpy() @ dsf.loc[els].to_numpy()
        out.append(pd.DataFrame(r_hat, index=dmu_hat.index, columns=dsf.columns))
        diag[str(m)] = {"elements": els, "score": score.loc[els].round(3).to_dict()}
    return pd.concat(out), diag
