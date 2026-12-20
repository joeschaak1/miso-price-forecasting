"""Hourly feature table for predicting a node's DA-RT spread, using only information available at decision time.

Decision time for operating day D is 10:00 EPT on D-1 (src/backtest/rules.py). Every feature group records
an `avail_*` timestamp, the moment it became public (or a conservative bound on it), and `check_no_lookahead`
asserts that all of them are <= the decision time.

Groups:
- calendar: hour ending (EST), day of week, month (no availability issue).
- price lags:
  - DA LMP and components for D-1. Published ~13:30 EST on D-2; bound used: 17:00 EST on D-2.
  - RT LMP for D-2 and earlier. Published as preliminary in near real time; bound: hour end + 1 h.
    We store FINAL RT prices, a stand-in for preliminary (documented in docs/backtest_rules.md).
  - Derived spreads: same hour D-2, 7-day same-hour mean ending D-2, D-2 daily mean.
- wind: MISO MOM forecast as of decision time (src/features/wind.py), hourly; its revision vs the
  previous file; daily mean and hourly ramp of the forecast; trailing 30-day forecast bias for that hour
  (errors from days <= D-2 only).
- margin: MOM peak-hour operating margin, load, committed and uncommitted capacity for D, MISO and North,
  from the latest file issued before decision time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.rules import decision_times, operating_day
from src.data.miso_lmp import PROCESSED_DIR as LMP_PROCESSED
from src.data.miso_wind import PROCESSED
from src.features.wind import asof_forecast

MISO_TZ = "EST"


def _hourly_index(start, end) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="h", tz="UTC")


def price_features(hub: pd.DataFrame) -> pd.DataFrame:
    """hub: hourly frame indexed by interval_start_utc with lmp_da, lmp_rt, congestion_da, congestion_rt, spread."""
    h = hub.sort_index()
    idx = h.index
    f = pd.DataFrame(index=idx)
    # DA of D-1 (same hour, 24 h back); available at 17:00 EST on D-2 (conservative)
    da = h[["lmp_da", "congestion_da", "energy_da"]].shift(24, freq="h").reindex(idx)
    f[["da_lmp_d1", "da_cong_d1", "da_energy_d1"]] = da.to_numpy()
    d1_start_est = (idx.tz_convert(MISO_TZ).normalize() - pd.Timedelta(days=1))
    f["avail_da_d1"] = (d1_start_est - pd.Timedelta(days=1) + pd.Timedelta(hours=17)).tz_convert("UTC")
    # RT-based lags (D-2 and earlier)
    sp = h["spread"]
    f["spread_d2"] = sp.shift(48, freq="h").reindex(idx).to_numpy()
    f["rt_lmp_d2"] = h["lmp_rt"].shift(48, freq="h").reindex(idx).to_numpy()
    f["rt_cong_d2"] = h["congestion_rt"].shift(48, freq="h").reindex(idx).to_numpy()
    lagged = [sp.shift(24 * k, freq="h").reindex(idx) for k in range(2, 9)]
    f["spread_same_hour_mean7_d2"] = pd.concat(lagged, axis=1).mean(axis=1).to_numpy()
    f["spread_same_hour_median28_d2"] = pd.concat([sp.shift(24 * k, freq="h").reindex(idx) for k in range(2, 30)],
                                                  axis=1).median(axis=1).to_numpy()
    est_day = operating_day(pd.Series(idx)).to_numpy()
    daily = sp.groupby(operating_day(pd.Series(sp.index)).to_numpy()).agg(["mean", "max", "min"])
    dd = pd.DatetimeIndex(est_day) - pd.Timedelta(days=2)
    f["spread_dmean_d2"] = daily["mean"].reindex(dd).to_numpy()
    f["rt_spike_d2"] = (-daily["min"]).reindex(dd).to_numpy()  # largest RT-above-DA excursion on D-2
    # last RT hour used ends at 24:00 EST on D-2; available ~1 h later
    f["avail_rt_d2"] = (idx.tz_convert(MISO_TZ).normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=1)).tz_convert("UTC")
    return f


def wind_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    fc = pd.read_parquet(PROCESSED / "wind_forecast_mom.parquet")
    a = asof_forecast(fc)
    W = a.pivot(index="interval_start_utc", columns="region", values="forecast_mw")
    iss = a[a.region == "MISO"].set_index("interval_start_utc")["issue_time_utc"]
    f = pd.DataFrame(index=idx)
    f["wind_fc_miso"] = W["MISO"].reindex(idx)
    f["wind_fc_north"] = W["North"].reindex(idx)
    f["avail_wind"] = iss.reindex(idx)
    # revision vs the previous issue (the file one day older than the as-of file) for the same hour
    prev = fc.merge(a[["interval_start_utc", "region", "issue_time_utc"]].rename(columns={"issue_time_utc": "asof_issue"}),
                    on=["interval_start_utc", "region"])
    prev = prev[prev.issue_time_utc < prev.asof_issue].sort_values("issue_time_utc").groupby(
        ["interval_start_utc", "region"]).tail(1)
    pv = prev.pivot(index="interval_start_utc", columns="region", values="forecast_mw")
    f["wind_rev_miso"] = f["wind_fc_miso"] - pv["MISO"].reindex(idx)
    f["wind_rev_north"] = f["wind_fc_north"] - pv["North"].reindex(idx)
    day = operating_day(pd.Series(idx)).to_numpy()
    f["wind_fc_dmean"] = f.groupby(day)["wind_fc_miso"].transform("mean")
    f["wind_fc_ramp"] = f["wind_fc_miso"].diff()
    f.loc[f.index.to_series().diff() != pd.Timedelta(hours=1), "wind_fc_ramp"] = np.nan
    # trailing bias, errors from operating days <= D-2 only
    act = pd.read_parquet(PROCESSED / "wind_actual_eia.parquet").set_index("interval_start_utc")["wind_mw_eia"]
    err = (W["MISO"] - act).dropna()
    he = err.index.tz_convert(MISO_TZ).hour
    eday = operating_day(pd.Series(err.index)).to_numpy()
    e = pd.DataFrame({"err": err.to_numpy(), "he": he, "day": eday})
    piv = e.pivot_table(index="day", columns="he", values="err")
    tb = piv.shift(2).rolling(30, min_periods=7).mean()  # row D uses days D-31..D-2
    he_idx = idx.tz_convert(MISO_TZ).hour
    f["wind_bias30"] = [tb.at[d, h] if (d in tb.index and h in tb.columns) else np.nan for d, h in zip(day, he_idx)]
    return f


def margin_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    m = pd.read_parquet(PROCESSED / "mom_margin.parquet")
    days = pd.DatetimeIndex(sorted(set(operating_day(pd.Series(idx)))))
    dec = pd.Series({d: decision_times(pd.Series([pd.Timestamp(d).tz_localize(MISO_TZ).tz_convert("UTC")])).iat[0]
                     for d in days})
    m = m.assign(decision=m["market_date"].map(dec))
    m = m[m["issue_time_utc"] <= m["decision"]].sort_values("issue_time_utc").groupby(["market_date", "region"]).tail(1)
    cols = ["margin_mw", "load_fc_peak_mw", "committed_mw", "uncommitted_mw", "uncommitted_lt4h_mw",
            "wind_fc_peak_mw", "solar_fc_peak_mw", "nsi_mw"]
    wide = []
    for reg, tag in [("MISO", "miso"), ("North", "north")]:
        r = m[m.region == reg].set_index("market_date")
        c = [x for x in cols if r[x].notna().any()]
        wide.append(r[c].add_prefix(f"mom_{tag}_"))
        if reg == "MISO":
            wide.append(r[["issue_time_utc"]].rename(columns={"issue_time_utc": "avail_margin"}))
    w = pd.concat(wide, axis=1)
    w["mom_miso_margin_pct"] = w["mom_miso_margin_mw"] / w["mom_miso_load_fc_peak_mw"]
    w["mom_north_net_load"] = w["mom_north_load_fc_peak_mw"] - w["mom_north_wind_fc_peak_mw"]
    day = operating_day(pd.Series(idx))
    return w.reindex(day.to_numpy()).set_axis(idx)


def build_features(node: str = "MINN.HUB") -> pd.DataFrame:
    if node != "MINN.HUB":
        raise NotImplementedError("only the MINN.HUB panel is cached so far")
    hub = pd.read_parquet(LMP_PROCESSED / "minn_hub_da_rt_hourly.parquet").set_index("interval_start_utc").sort_index()
    idx = hub.index
    est = idx.tz_convert(MISO_TZ)
    X = pd.DataFrame({"he": est.hour + 1, "dow": est.dayofweek, "month": est.month}, index=idx)
    X = X.join(price_features(hub)).join(wind_features(idx)).join(margin_features(idx))
    X["target_spread"] = hub["spread"]
    X["lmp_da"], X["lmp_rt"] = hub["lmp_da"], hub["lmp_rt"]
    X["decision_utc"] = decision_times(pd.Series(idx)).set_axis(idx)
    return X


def build_price_features(hub: pd.DataFrame) -> pd.DataFrame:
    """Calendar + price features only, for any hub frame (e.g. the long 2015+ history where wind/margin data don't exist).

    hub: indexed by interval_start_utc with lmp_da, energy_da, congestion_da, lmp_rt, congestion_rt, spread.
    """
    hub = hub.sort_index()
    idx = hub.index
    est = idx.tz_convert(MISO_TZ)
    X = pd.DataFrame({"he": est.hour + 1, "dow": est.dayofweek, "month": est.month}, index=idx)
    X = X.join(price_features(hub))
    X["target_spread"] = hub["spread"]
    X["lmp_da"], X["lmp_rt"] = hub["lmp_da"], hub["lmp_rt"]
    X["decision_utc"] = decision_times(pd.Series(idx)).set_axis(idx)
    return X


AVAIL_COLS = ["avail_da_d1", "avail_rt_d2", "avail_wind", "avail_margin"]


def check_no_lookahead(X: pd.DataFrame) -> None:
    for c in [c for c in AVAIL_COLS if c in X.columns]:
        late = X[c].notna() & (X[c] > X["decision_utc"])
        if late.any():
            raise ValueError(f"{c}: {late.sum()} rows available after decision time, e.g. {X.index[late][0]}")


def feature_columns(X: pd.DataFrame, groups=("calendar", "price", "wind", "margin")) -> list[str]:
    g = {
        "calendar": ["he", "dow", "month"],
        "price": ["da_lmp_d1", "da_cong_d1", "da_energy_d1", "spread_d2", "rt_lmp_d2", "rt_cong_d2",
                  "spread_same_hour_mean7_d2", "spread_same_hour_median28_d2", "spread_dmean_d2", "rt_spike_d2"],
        "wind": ["wind_fc_miso", "wind_fc_north", "wind_rev_miso", "wind_rev_north", "wind_fc_dmean",
                 "wind_fc_ramp", "wind_bias30"],
        "margin": [c for c in X.columns if c.startswith("mom_")],
    }
    return [c for k in groups for c in g[k]]
