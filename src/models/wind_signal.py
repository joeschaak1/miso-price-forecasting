"""Node-level tests of the HRRR-physics wind signal (notebook 08).

Signal (known at the DA decision time): d = physics forecast (06z D-1 HRRR -> power curves, North region) minus MISO's as-of
North forecast. Ceiling (not known at bid time): e = actual North wind minus MISO's forecast.

`lomo_tercile_gap`: leave-one-month-out. In the training months, pick the K nodes whose DA-RT LMP spread correlates most with d
(Spearman), and the signal's tercile cut-points. In the held-out month, report the mean spread of those nodes in top-tercile hours
minus bottom-tercile hours. That is the gross value of a long-short virtual position per MWh x 2. Node selection never uses the held-out month.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def node_correlations(spread: pd.DataFrame, signals: dict[str, pd.Series]) -> pd.DataFrame:
    """Spearman correlation of each node's spread with each signal (aligned on the index)."""
    r = spread.rank()
    return pd.DataFrame({k: r.corrwith(s.reindex(spread.index).rank()) for k, s in signals.items()})


def lomo_tercile_gap(spread: pd.DataFrame, select_on: pd.Series, signal: pd.Series, months: pd.Index, K: int = 20,
                     extra: pd.DataFrame | None = None, n_boot: int = 1000, seed: int = 0, forward_only: bool = False) -> dict:
    """Held-out top-minus-bottom tercile gap of the K-node average spread, per month and pooled, with a day-block bootstrap CI.

    forward_only=True: train only on months before the test month (walk-forward); the first month is never tested.
    """
    day = spread.index.tz_convert("EST").tz_localize(None).normalize()
    per_month, pieces = {}, []
    ms = sorted(months.unique())
    for m in (ms[1:] if forward_only else ms):
        tr, te = ((months < m) if forward_only else (months != m)), months == m
        nodes = spread[tr].rank().corrwith(select_on[tr].rank()).nlargest(K).index
        lo, hi = signal[tr].quantile([1 / 3, 2 / 3])
        s = signal[te]
        g = spread.loc[te, nodes].mean(axis=1)
        b = np.where(s > hi, 1, np.where(s < lo, -1, 0))
        per_month[m] = {"gap": g[b == 1].mean() - g[b == -1].mean(), "n_top": int((b == 1).sum()), "n_bottom": int((b == -1).sum())}
        if extra is not None:
            ge = extra.loc[te, nodes].mean(axis=1)
            per_month[m]["gap_extra"] = ge[b == 1].mean() - ge[b == -1].mean()
        pieces.append(pd.DataFrame({"g": g.to_numpy(), "b": b, "day": day[te]}))
    p = pd.concat(pieces)
    p = p[p.b != 0]
    gap = lambda x: x[x.b == 1].g.mean() - x[x.b == -1].g.mean()
    by = {k: v for k, v in p.groupby("day")}
    days = np.array(list(by))
    rng = np.random.default_rng(seed)
    sims = [gap(pd.concat([by[x] for x in rng.choice(days, len(days))])) for _ in range(n_boot)]
    return {"per_month": pd.DataFrame(per_month).T, "pooled": gap(p), "ci95": tuple(np.percentile(sims, [2.5, 97.5])),
            "p_le_0": float(np.mean(np.array(sims) <= 0))}


def walk_forward_long_short(spread: pd.DataFrame, signal: pd.Series, months: pd.Index, costs, K: int = 20,
                            min_train_months: int = 3) -> pd.DataFrame:
    """Strict walk-forward virtual P&L, per hour, for one MW at each of K nodes (results averaged over nodes).

    For each test month m (after `min_train_months`): using months < m only, pick the K nodes whose spread correlates most with
    `signal` (Spearman) and the signal's tercile cut-points. In month m, inc at those nodes in top-tercile hours and dec in
    bottom-tercile hours. P&L = position x spread - per-MWh cost (costs.inc / costs.dec).
    """
    ms = sorted(months.unique())
    out = []
    for m in ms[min_train_months:]:
        tr, te = months < m, months == m
        nodes = spread[tr].rank().corrwith(signal[tr].rank()).nlargest(K).index
        lo, hi = signal[tr].quantile([1 / 3, 2 / 3])
        s = signal[te].to_numpy()
        pos = np.where(s > hi, 1.0, np.where(s < lo, -1.0, 0.0))
        g = spread.loc[te, nodes].mean(axis=1).to_numpy()
        cost = np.where(pos > 0, costs.inc, np.where(pos < 0, costs.dec, 0.0))
        out.append(pd.DataFrame({"month": m, "pos": pos, "spread": g, "gross": pos * g, "net": pos * g - cost},
                                index=spread.index[te]))
    return pd.concat(out)


def day_bootstrap(hourly: pd.DataFrame, col: str = "gross", n_boot: int = 2000, seed: int = 0) -> dict:
    """$/traded MWh of `col` and a day-block bootstrap: 95% CI and one-sided P(<= 0)."""
    day = hourly.index.tz_convert("EST").tz_localize(None).normalize()
    d = pd.DataFrame({"v": hourly[col].to_numpy(), "n": np.abs(hourly.pos.to_numpy())}).groupby(day).sum()
    rng = np.random.default_rng(seed)
    v, n = d.v.to_numpy(), d.n.to_numpy()
    sims = np.array([(v[i].sum() / n[i].sum()) for i in (rng.integers(0, len(d), len(d)) for _ in range(n_boot))])
    return {"per_mwh": v.sum() / n.sum(), "total": v.sum(), "days": len(d), "ci95": tuple(np.percentile(sims, [2.5, 97.5])),
            "p_le_0": float(np.mean(sims <= 0)), "excl_best10": v.sum() - np.sort(v)[-10:].sum()}


def load_node_spread_long() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide hourly DA-RT spread (LMP, congestion) for panel nodes: archive 2023-01..2024-11 + node panel 2024-12+."""
    from src.data.miso_lmp_hist import load, RAW_PANEL, PROCESSED
    out = {}
    for comp, fname in [("lmp", "lmp"), ("congestion", "congestion")]:
        w = {}
        for m in ("da", "rt"):
            h = load(m, raw=RAW_PANEL).pivot_table(index="interval_start_utc", columns="location", values=comp)
            cur = pd.read_parquet(PROCESSED / f"node_panel_{m}_{fname}.parquet")
            w[m] = pd.concat([h[(h.index < cur.index.min()) | (h.index > cur.index.max())], cur]).sort_index()
        out[comp] = w["da"] - w["rt"]
    return out["lmp"], out["congestion"]
