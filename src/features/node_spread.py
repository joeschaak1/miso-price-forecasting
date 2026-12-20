"""Features for node-minus-hub DA-RT spread trades (the congestion-spread test, notebook 09).

Trade: inc 1 MW at node n and dec 1 MW at MINN.HUB (or the reverse). The P&L per MWh pair is
    r[n,t] = (DA_n - RT_n) - (DA_hub - RT_hub)
           = congestion-spread difference + loss-spread difference (the energy component is identical and cancels).

Every feature is available before the decision time (10:00 EPT on D-1), following src/features/build.price_features:
DA results for D-1 at 17:00 EST on D-2 (conservative), RT for D-2 at 01:00 EST on D-1, and the as-of MOM wind forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.rules import decision_times
from src.data.miso_lmp_hist import RAW_PANEL, PROCESSED, load
from src.data.miso_wind import MISO_TZ

HUB = "MINN.HUB"
UPPER_MIDWEST_AREAS = ("MEC", "ALTW", "NSP", "OTP", "MDU", "GRE", "MP", "SMP", "MPW", "DPC", "WPS", "ALTE", "MGE", "WEC")


def load_panel_long() -> dict[str, pd.DataFrame]:
    """Wide hourly DA/RT LMP and congestion for panel nodes: archive (lmp_hist_panel) outside the node panel's range, node panel inside it."""
    out = {}
    for comp in ("lmp", "congestion"):
        for m in ("da", "rt"):
            h = load(m, raw=RAW_PANEL).pivot_table(index="interval_start_utc", columns="location", values=comp)
            cur = pd.read_parquet(PROCESSED / f"node_panel_{m}_{comp}.parquet")
            # archive before the node panel starts, and after it ends (forward months fetched later with miso_lmp_hist --panel)
            outside = (h.index < cur.index.min()) | (h.index > cur.index.max())
            out[f"{comp}_{m}"] = pd.concat([h[outside], cur]).sort_index()
    return out


def choose_nodes(P: dict[str, pd.DataFrame], n: int = 60, seed: int = 0, min_cover: float = 0.97) -> list[str]:
    """Fixed random sample of Upper-Midwest nodes (stratified by area prefix) with near-complete data. Uses coverage only, no outcomes."""
    sp = P["lmp_da"] - P["lmp_rt"]
    cover = sp.notna().mean()
    cand = [c for c in cover.index[cover >= min_cover] if c.split(".")[0] in UPPER_MIDWEST_AREAS and c != HUB]
    rng = np.random.default_rng(seed)
    by_area = pd.Series(cand).groupby(pd.Series(cand).str.split(".").str[0])
    picks = []
    for _, g in by_area:  # proportional allocation, at least 1 per area
        k = max(1, round(n * len(g) / len(cand)))
        picks += list(rng.choice(g.to_numpy(), min(k, len(g)), replace=False))
    return sorted(picks)[: n + 5]


def _same_hour_lags(s: pd.DataFrame, ks) -> list[pd.DataFrame]:
    return [s.shift(24 * k, freq="h").reindex(s.index) for k in ks]


def node_features(P: dict[str, pd.DataFrame], nodes: list[str], wind: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long (hour x node) frame: features, target r, and the availability columns used by the look-ahead check."""
    idx = P["lmp_da"].index
    sp = (P["lmp_da"] - P["lmp_rt"])
    r = sp[nodes].sub(sp[HUB], axis=0)                                   # target: node-minus-hub spread
    dcong = P["congestion_da"][nodes].sub(P["congestion_da"][HUB], axis=0)  # DA relative congestion (level)
    rcong = P["congestion_rt"][nodes].sub(P["congestion_rt"][HUB], axis=0)

    f = {
        "r_d2": r.shift(48, freq="h").reindex(idx),
        "r_mean7_d2": pd.concat(_same_hour_lags(r, range(2, 9))).groupby(level=0).mean().reindex(idx),
        "r_med28_d2": pd.concat(_same_hour_lags(r, range(2, 30))).groupby(level=0).median().reindex(idx),
        "dacong_d1": dcong.shift(24, freq="h").reindex(idx),
        "dacong_mean7_d1": pd.concat(_same_hour_lags(dcong, range(1, 8))).groupby(level=0).mean().reindex(idx),
        "rtcong_d2": rcong.shift(48, freq="h").reindex(idx),
    }
    est = idx.tz_convert(MISO_TZ)
    day = est.normalize()
    for name, frame in [("r", r), ("dacong", dcong)]:
        lag = 2 if name == "r" else 1
        dm = frame.groupby(day.tz_localize(None)).mean()
        f[f"{name}_dmean_d{lag}"] = dm.reindex(day.tz_localize(None) - pd.Timedelta(days=lag)).set_axis(idx)

    long = pd.concat({k: v.stack(future_stack=True) for k, v in f.items()}, axis=1)
    long.index.names = ["interval_start_utc", "node"]
    long["target"] = r.stack(future_stack=True)
    t = long.index.get_level_values(0)
    te = t.tz_convert(MISO_TZ)
    long["he"], long["dow"], long["month"] = te.hour + 1, te.dayofweek, te.month
    long["node_code"] = pd.Categorical(long.index.get_level_values(1), categories=nodes).codes
    long["avail_da_d1"] = (te.normalize() - pd.Timedelta(days=2) + pd.Timedelta(hours=17)).tz_convert("UTC")
    long["avail_rt_d2"] = (te.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=1)).tz_convert("UTC")
    long["decision_utc"] = decision_times(pd.Series(t)).to_numpy()
    if wind is not None:
        w = wind.reindex(t)
        for c in wind.columns:
            long[c] = w[c].to_numpy()
    return long


def check_no_lookahead(X: pd.DataFrame) -> None:
    for c in [c for c in X.columns if c.startswith("avail_")]:
        late = X[c].notna() & (X[c] > X["decision_utc"])
        if late.any():
            raise ValueError(f"{c}: {int(late.sum())} rows available after decision time")


PRICE_FEATURES = ["r_d2", "r_mean7_d2", "r_med28_d2", "r_dmean_d2", "dacong_d1", "dacong_mean7_d1", "dacong_dmean_d1", "rtcong_d2"]
CAL_FEATURES = ["he", "dow", "month", "node_code"]


def tail_features(P: dict[str, pd.DataFrame], nodes: list[str], big: float = 20.0) -> pd.DataFrame:
    """Long (hour x node) features describing recent *extremes*, all from operating day D-2 or earlier (RT-based)
    or D-1 (DA-based), matching the availability rules of node_features:

    r_dmin_d2 / r_dmax_d2: min / max of the node-minus-hub spread on D-2
    r_q05_28_d2 / r_q95_28_d2: 5th / 95th percentile of hourly r over D-29..D-2
    r_low_freq7_d2 / r_high_freq7_d2: share of hours with r < -big / r > big over D-8..D-2
    rtcong_sd7_d2: SD of the node's RT relative congestion over D-8..D-2
    hub_spread_dmin_d2 / hub_spread_dmean_d2: hub DA-RT spread on D-2 (system stress)
    hub_da_dmax_d1: max hub DA LMP on D-1 (known since D-2 evening)
    """
    idx = P["lmp_da"].index
    sp = P["lmp_da"] - P["lmp_rt"]
    r = sp[nodes].sub(sp[HUB], axis=0)
    rc = P["congestion_rt"][nodes].sub(P["congestion_rt"][HUB], axis=0)
    est = idx.tz_convert(MISO_TZ)
    day = pd.DatetimeIndex(est.normalize().tz_localize(None))
    days = pd.DatetimeIndex(day.unique())

    def daily(frame, fn):
        return frame.groupby(day).agg(fn)

    def back(dly: pd.DataFrame, lag: int) -> pd.DataFrame:  # value of daily frame at (D - lag), broadcast to hours
        return dly.reindex(day - pd.Timedelta(days=lag)).set_axis(idx)

    def window(frame: pd.DataFrame, fn: str, first: int, last: int, q: float | None = None) -> pd.DataFrame:
        """Statistic over hours of days D-last..D-first (inclusive), computed per day then broadcast."""
        out = {}
        g = {d: v for d, v in frame.groupby(day)}
        dlist = list(days)
        pos = {d: i for i, d in enumerate(dlist)}
        for d in dlist:
            i = pos[d]
            chunk = [g[dlist[j]] for j in range(i - last, i - first + 1) if 0 <= j < len(dlist)]
            if not chunk:
                continue
            c = pd.concat(chunk)
            out[d] = c.quantile(q) if q is not None else getattr(c, fn)()
        return pd.DataFrame(out).T.reindex(day).set_axis(idx)

    f = {
        "r_dmin_d2": back(daily(r, "min"), 2),
        "r_dmax_d2": back(daily(r, "max"), 2),
        "r_q05_28_d2": window(r, "", 2, 29, 0.05),
        "r_q95_28_d2": window(r, "", 2, 29, 0.95),
        "r_low_freq7_d2": window((r < -big).astype(float).where(r.notna()), "mean", 2, 8),
        "r_high_freq7_d2": window((r > big).astype(float).where(r.notna()), "mean", 2, 8),
        "rtcong_sd7_d2": window(rc, "std", 2, 8),
    }
    long = pd.concat({k: v.stack(future_stack=True) for k, v in f.items()}, axis=1)
    long.index.names = ["interval_start_utc", "node"]
    hub = pd.DataFrame({"hub_spread_dmin_d2": back(daily(sp[[HUB]], "min"), 2)[HUB],
                        "hub_spread_dmean_d2": back(daily(sp[[HUB]], "mean"), 2)[HUB],
                        "hub_da_dmax_d1": back(daily(P["lmp_da"][[HUB]], "max"), 1)[HUB]})
    t = long.index.get_level_values(0)
    return long.join(pd.DataFrame(hub.reindex(t).to_numpy(), index=long.index, columns=hub.columns))


TAIL_FEATURES = ["r_dmin_d2", "r_dmax_d2", "r_q05_28_d2", "r_q95_28_d2", "r_low_freq7_d2", "r_high_freq7_d2", "rtcong_sd7_d2",
                 "hub_spread_dmin_d2", "hub_spread_dmean_d2", "hub_da_dmax_d1"]
