import numpy as np
import pandas as pd
import pytest

from src.backtest import walkforward as wf
from src.features.build import price_features


def _hub(days=12):
    idx = pd.date_range("2026-07-01 05:00", periods=24 * days, freq="h", tz="UTC")  # HE1 EST of Jul 1
    rng = np.random.default_rng(0)
    da = 30 + rng.normal(size=len(idx)); rt = 28 + rng.normal(size=len(idx))
    return pd.DataFrame({"lmp_da": da, "lmp_rt": rt, "congestion_da": 0.0, "congestion_rt": 0.0, "energy_da": da,
                         "spread": da - rt}, index=idx)


def test_price_lags_are_what_they_claim():
    h = _hub(); f = price_features(h)
    t = h.index[24 * 10 + 7]  # some hour on day 11
    assert f.at[t, "da_lmp_d1"] == h.at[t - pd.Timedelta(hours=24), "lmp_da"]
    assert f.at[t, "spread_d2"] == h.at[t - pd.Timedelta(hours=48), "spread"]
    same = [h.at[t - pd.Timedelta(hours=24 * k), "spread"] for k in range(2, 9)]
    assert np.isclose(f.at[t, "spread_same_hour_mean7_d2"], np.mean(same))
    # nothing from D-1's RT or D's prices: availability bounds precede the decision time
    from src.backtest.rules import decision_time_utc
    d = t.tz_convert("EST").normalize().tz_localize(None)
    assert f.at[t, "avail_rt_d2"] <= decision_time_utc(d) and f.at[t, "avail_da_d1"] <= decision_time_utc(d)


def test_walk_forward_trains_only_on_known_outcomes(monkeypatch):
    idx = pd.date_range("2025-01-01 05:00", "2025-08-31 04:00", freq="h", tz="UTC")
    X = pd.DataFrame({"f": np.arange(len(idx), dtype=float), "target_spread": 1.0, "lmp_da": 1.0, "lmp_rt": 0.0,
                      "spread_same_hour_median28_d2": 0.0}, index=idx)
    seen = []

    class Spy:
        def __init__(self, *a, **k): pass
        def fit(self, Xt, yt): seen.append(Xt.index.max()); return self
        def predict(self, Xt): return np.zeros(len(Xt))
    monkeypatch.setattr(wf, "HistGradientBoostingRegressor", Spy)
    P = wf.walk_forward_predict(X, [wf.GBMSpec("g", ["f"], quantiles=(0.5,))], first_test="2025-07-01")
    # first refit (July) may use outcomes only through operating day Jun 29 (EST) = 05:00 UTC Jun 30 exclusive
    assert seen[0] < pd.Timestamp("2025-06-30 05:00", tz="UTC")
    assert P.index.min() == pd.Timestamp("2025-07-01 05:00", tz="UTC")


def test_positions_respect_costs():
    from src.backtest.rules import COSTS
    c = COSTS["base"]
    q = pd.Series([c.inc + 0.01, c.inc - 0.01, -c.dec - 0.01, 0.0])
    assert wf.positions(q, "base").tolist() == [1.0, 0.0, -1.0, 0.0]
