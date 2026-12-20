"""Walk-forward model and trading rule for node-minus-hub spread trades (notebook 09).

Model: one pooled quantile (median) gradient-boosting model across nodes, refit monthly on an expanding window with a 2-day
outcome gap (the latest target available at decision time is D-2). Rule: trade the pair in the predicted direction when |prediction|
exceeds the trailing `pct` quantile of |earlier out-of-sample predictions| (pooled over nodes). This is the hub rule's logic applied
to the pair.

Costs: a pair is one inc plus one dec, so it pays inc + dec per MWh (no netting of RSG across the two legs is assumed; conservative).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def walk_forward(X: pd.DataFrame, features: list[str], first_test: str, end: str | None = None, max_train_rows: int = 600_000,
                 seed: int = 0, quantile: float = 0.5, loss: str = "quantile", train_start: str | None = None) -> pd.Series:
    """Out-of-sample median predictions for every (hour, node) row from `first_test` (EST month start) onward."""
    t = X.index.get_level_values(0)
    month = t.tz_convert("EST").tz_localize(None).to_period("M")
    tests = pd.period_range(first_test, end or month.max(), freq="M")
    rng = np.random.default_rng(seed)
    preds = []
    for m in tests:
        cutoff = pd.Timestamp(m.start_time).tz_localize("EST") - pd.Timedelta(days=2)
        tr = (t < cutoff) & X.target.notna().to_numpy()
        if train_start:
            tr &= t >= pd.Timestamp(train_start, tz="EST")
        tri = np.flatnonzero(tr)
        if len(tri) > max_train_rows:
            tri = np.sort(rng.choice(tri, max_train_rows, replace=False))
        te = np.flatnonzero(month == m)
        if len(te) == 0:
            continue
        kw = {"loss": "quantile", "quantile": quantile} if loss == "quantile" else {"loss": loss}
        mdl = HistGradientBoostingRegressor(**kw, max_iter=300, learning_rate=0.05,
                                            max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
                                            categorical_features=[features.index("node_code")] if "node_code" in features else None,
                                            random_state=seed)
        mdl.fit(X.iloc[tri][features], X.iloc[tri].target)
        preds.append(pd.Series(mdl.predict(X.iloc[te][features]), index=X.index[te]))
    return pd.concat(preds).rename("pred")


def trailing_abs_threshold(pred: pd.Series, pct: float = 0.8, warmup_months: int = 1) -> pd.Series:
    """Per row: the `pct` quantile of |pred| over all earlier months' out-of-sample predictions (NaN during warm-up)."""
    month = pred.index.get_level_values(0).tz_convert("EST").tz_localize(None).to_period("M")
    a = pred.abs()
    thr = {}
    ms = sorted(month.unique())
    for i, m in enumerate(ms):
        thr[m] = np.nan if i < warmup_months else a[month < m].quantile(pct)
    return pd.Series(month.map(thr).to_numpy(), index=pred.index)


def pair_positions(pred: pd.Series, pct: float = 0.8) -> pd.Series:
    """+1 = inc node / dec hub, -1 = dec node / inc hub, 0 = no trade."""
    thr = trailing_abs_threshold(pred, pct)
    return pd.Series(np.where(pred.abs() > thr, np.sign(pred), 0.0), index=pred.index)


def pair_pnl(pos: pd.Series, target: pd.Series, cost_per_pair: float) -> pd.DataFrame:
    g = pos * target.reindex(pos.index)
    return pd.DataFrame({"pos": pos, "gross": g, "net": g - cost_per_pair * pos.abs()})


def day_bootstrap(df: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """$/traded pair-MWh with a day-block bootstrap (95% CI, one-sided P(<= 0))."""
    day = df.index.get_level_values(0).tz_convert("EST").tz_localize(None).normalize()
    d = pd.DataFrame({"v": df[col].to_numpy(), "n": df.pos.abs().to_numpy()}).groupby(day).sum()
    v, n = d.v.to_numpy(), d.n.to_numpy()
    rng = np.random.default_rng(seed)
    sims = np.array([v[i].sum() / max(n[i].sum(), 1) for i in (rng.integers(0, len(d), len(d)) for _ in range(n_boot))])
    return {"per_mwh": v.sum() / max(n.sum(), 1), "total": v.sum(), "mwh": n.sum(), "days": len(d),
            "ci95": tuple(np.percentile(sims, [2.5, 97.5])), "p_le_0": float(np.mean(sims <= 0)),
            "excl_best10": v.sum() - np.sort(v)[-10:].sum()}


def walk_forward_tail(X: pd.DataFrame, features: list[str], first_test: str, end: str | None = None, big: float = 20.0,
                      max_train_rows: int = 600_000, seed: int = 0, train_start: str | None = None) -> pd.DataFrame:
    """Tail model: two classifiers per monthly refit, P(r > big) and P(r < -big). Returns p_up, p_down and
    score = p_up - p_down (trade sign(score) when |score| is large), same walk-forward protocol as walk_forward."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    t = X.index.get_level_values(0)
    month = t.tz_convert("EST").tz_localize(None).to_period("M")
    rng = np.random.default_rng(seed)
    out = []
    for m in pd.period_range(first_test, end or month.max(), freq="M"):
        cutoff = pd.Timestamp(m.start_time).tz_localize("EST") - pd.Timedelta(days=2)
        tr = (t < cutoff) & X.target.notna().to_numpy()
        if train_start:
            tr &= t >= pd.Timestamp(train_start, tz="EST")
        tri = np.flatnonzero(tr)
        if len(tri) > max_train_rows:
            tri = np.sort(rng.choice(tri, max_train_rows, replace=False))
        te = np.flatnonzero(month == m)
        if len(te) == 0:
            continue
        Xtr, ytr, Xte = X.iloc[tri][features], X.iloc[tri].target.to_numpy(), X.iloc[te][features]
        res = {}
        for name, lab in [("p_up", ytr > big), ("p_down", ytr < -big)]:
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                                 l2_regularization=1.0, random_state=seed,
                                                 categorical_features=[features.index("node_code")] if "node_code" in features else None)
            clf.fit(Xtr, lab)
            res[name] = clf.predict_proba(Xte)[:, 1]
        out.append(pd.DataFrame(res, index=X.index[te]))
    o = pd.concat(out)
    o["score"] = o.p_up - o.p_down
    return o
