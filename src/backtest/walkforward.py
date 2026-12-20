"""Walk-forward spread forecasting and virtual-trading backtest.

Protocol:
- Monthly refits on an expanding window of all hours whose RT outcome is known at the refit's first
  decision time (operating days <= D-2 relative to the first test day). Minimum 180 days of training.
- Each model predicts quantiles of the hourly DA-RT spread. Trade 1 MW per hour:
  inc if the predicted median > inc cost, dec if < -(dec cost); otherwise no trade.
  Costs are charged by src.backtest.rules.virtual_pnl, under the cost scenario being evaluated.
- Models:
  zero        no trade (the "zero spread" forecast)
  always_inc  inc every hour (exploits the unconditional positive median)
  seasonal    28-day same-hour median of past spreads (lags >= 2 days)
  gbm_*       sklearn HistGradientBoosting, quantile loss, on a feature subset
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.backtest.rules import COSTS, virtual_pnl

MISO_TZ = "EST"


@dataclass
class GBMSpec:
    name: str
    features: list[str]
    quantiles: tuple[float, ...] = (0.25, 0.5, 0.75)
    params: dict | None = None


def _gbm(q: float, params: dict | None) -> HistGradientBoostingRegressor:
    p = dict(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
             min_samples_leaf=100, l2_regularization=1.0, random_state=0)
    p.update(params or {})
    return HistGradientBoostingRegressor(**p)


def month_starts(X: pd.DataFrame, first_test: str) -> list[pd.Timestamp]:
    days = X.index.tz_convert(MISO_TZ).tz_localize(None).normalize()
    months = pd.date_range(pd.Timestamp(first_test), days.max(), freq="MS")
    return list(months)


def walk_forward_predict(X: pd.DataFrame, specs: list[GBMSpec], first_test: str = "2025-06-01",
                         min_train_days: int = 180) -> pd.DataFrame:
    """Return a frame indexed like the test hours: predicted quantiles per model plus target/prices."""
    day = X.index.tz_convert(MISO_TZ).tz_localize(None).normalize()
    y = X["target_spread"]
    out = []
    for m0 in month_starts(X, first_test):
        m1 = m0 + pd.offsets.MonthBegin(1)
        test = (day >= m0) & (day < m1)
        train = (day <= m0 - pd.Timedelta(days=2)) & y.notna()  # outcomes known at first decision of the month
        if test.sum() == 0 or (day[train].nunique() < min_train_days):
            continue
        res = pd.DataFrame(index=X.index[test])
        for s in specs:
            for q in s.quantiles:
                mdl = _gbm(q, s.params).fit(X.loc[train, s.features], y[train])
                res[f"{s.name}_q{int(q * 100)}"] = mdl.predict(X.loc[test, s.features])
        out.append(res)
    P = pd.concat(out)
    P["seasonal_q50"] = X.loc[P.index, "spread_same_hour_median28_d2"]
    P["zero_q50"] = 0.0
    P["always_inc_q50"] = np.inf
    for c in ["target_spread", "lmp_da", "lmp_rt"]:
        P[c] = X.loc[P.index, c]
    return P


def positions(q50: pd.Series, scenario: str) -> np.ndarray:
    c = COSTS[scenario]
    return np.where(q50 > c.inc, 1.0, np.where(q50 < -c.dec, -1.0, 0.0))


def evaluate(P: pd.DataFrame, models: list[str], scenarios=("low", "base", "stress")) -> pd.DataFrame:
    """P&L summary per model and cost scenario (position decided under that scenario's costs)."""
    rows = []
    day = P.index.tz_convert(MISO_TZ).tz_localize(None).normalize()
    for m in models:
        q50 = P[f"{m}_q50"]
        fin = np.isfinite(q50)
        mae = (q50[fin] - P.target_spread[fin]).abs().mean() if fin.any() else np.nan
        for sc in scenarios:
            pos = positions(q50.fillna(0), sc)
            pnl = pd.Series(virtual_pnl(P.lmp_da, P.lmp_rt, pos, sc), index=P.index)
            daily = pnl.groupby(day).sum()
            traded = np.abs(pos).sum()
            rows.append({
                "model": m, "costs": sc, "MAE": mae, "MWh traded": traded,
                "share inc": (pos > 0).sum() / max(traded, 1),
                "$/MWh": pnl.sum() / traded if traded else 0.0, "total $": pnl.sum(),
                "hit": (pnl[pos != 0] > 0).mean() if traded else np.nan,
                "worst day $": daily.min(), "daily Sharpe (ann.)": daily.mean() / daily.std() * np.sqrt(365) if daily.std() > 0 else 0.0,
            })
    return pd.DataFrame(rows)


def block_bootstrap_diff(P: pd.DataFrame, a: str, b: str, scenario: str = "base", block_days: int = 7,
                         n: int = 2000, seed: int = 0) -> dict:
    """Bootstrap the difference in total daily P&L between models a and b, resampling weekly blocks."""
    day = P.index.tz_convert(MISO_TZ).tz_localize(None).normalize()

    def daily(m):
        pos = positions(P[f"{m}_q50"].fillna(0), scenario)
        return pd.Series(virtual_pnl(P.lmp_da, P.lmp_rt, pos, scenario), index=P.index).groupby(day).sum()

    d = (daily(a) - daily(b)).to_numpy()
    nb = int(np.ceil(len(d) / block_days))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(d) - block_days + 1, size=(n, nb))
    sims = np.array([np.concatenate([d[s:s + block_days] for s in row])[:len(d)].mean() for row in starts])
    return {"mean daily diff $": d.mean(), "ci95": tuple(np.percentile(sims, [2.5, 97.5])), "p(diff<=0)": (sims <= 0).mean()}


def walk_forward_classify(X: pd.DataFrame, event: pd.Series, features: list[str], first_test: str = "2025-06-01") -> pd.Series:
    """Walk-forward monthly-refit probability of a binary event (e.g. a spread spike), same protocol as above."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    day = X.index.tz_convert(MISO_TZ).tz_localize(None).normalize()
    known = X["target_spread"].notna()
    out = []
    for m0 in month_starts(X, first_test):
        te = (day >= m0) & (day < m0 + pd.offsets.MonthBegin(1))
        tr = (day <= m0 - pd.Timedelta(days=2)) & known
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                             l2_regularization=1.0, random_state=0)
        clf.fit(X.loc[tr, features], event[tr].astype(int))
        out.append(pd.Series(clf.predict_proba(X.loc[te, features])[:, 1], index=X.index[te]))
    return pd.concat(out)


def trailing_monthly_threshold(pred: pd.Series, pct: float = 0.8) -> pd.Series:
    """For each test month, the pct-quantile of the model's predictions in all EARLIER test months (NaN in the first)."""
    mon = pred.index.tz_convert(MISO_TZ).tz_localize(None).to_period("M")
    thr = pd.Series(np.nan, index=pred.index)
    for mm in sorted(mon.unique())[1:]:
        thr[mon == mm] = pred[mon < mm].quantile(pct)
    return thr


def selective_inc_positions(pred: pd.Series, pct: float = 0.8) -> np.ndarray:
    """PRE-REGISTERED RULE (2026-12-19, docs/preregistration.md): inc 1 MW when the predicted median spread
    exceeds the trailing pct-quantile of past predictions; otherwise no trade. No decs."""
    thr = trailing_monthly_threshold(pred, pct)
    return ((pred > thr) & thr.notna()).astype(float).to_numpy()
