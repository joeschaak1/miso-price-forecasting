import numpy as np
import pandas as pd
import pytest

from src.features.node_spread import node_features, check_no_lookahead, HUB
from src.models.congestion_spread import pair_positions, trailing_abs_threshold, pair_pnl


def _panel(days=40, seed=0):
    idx = pd.date_range("2025-01-01 05:00", periods=24 * days, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    cols = [HUB, "A.N1", "B.N2"]
    mk = lambda: pd.DataFrame(rng.normal(size=(len(idx), 3)) * 10 + 30, index=idx, columns=cols)
    return {"lmp_da": mk(), "lmp_rt": mk(), "congestion_da": mk(), "congestion_rt": mk()}


def test_target_is_node_minus_hub_spread_and_no_lookahead():
    P = _panel()
    X = node_features(P, ["A.N1", "B.N2"])
    check_no_lookahead(X)
    t = P["lmp_da"].index[100]
    exp = (P["lmp_da"].loc[t, "A.N1"] - P["lmp_rt"].loc[t, "A.N1"]) - (P["lmp_da"].loc[t, HUB] - P["lmp_rt"].loc[t, HUB])
    assert X.loc[(t, "A.N1"), "target"] == pytest.approx(exp)
    # the D-2 lag equals the target 48 hours earlier
    assert X.loc[(t, "A.N1"), "r_d2"] == pytest.approx(X.loc[(t - pd.Timedelta(hours=48), "A.N1"), "target"])


def test_lookahead_check_catches_late_feature():
    X = node_features(_panel(), ["A.N1"])
    X["avail_bad"] = X["decision_utc"] + pd.Timedelta(hours=1)
    with pytest.raises(ValueError):
        check_no_lookahead(X)


def test_threshold_uses_only_earlier_months():
    idx = pd.MultiIndex.from_product([pd.date_range("2025-01-01 05:00", "2025-03-31", freq="h", tz="UTC"), ["n"]])
    pred = pd.Series(1.0, index=idx)
    est_month = idx.get_level_values(0).tz_convert("EST").month
    pred[est_month == 3] = 100.0  # March predictions must not move March's threshold
    thr = trailing_abs_threshold(pred, 0.8)
    assert thr[est_month == 3].max() == pytest.approx(1.0)
    pos = pair_positions(pred, 0.8)
    assert (pos[est_month == 3] == 1).all() and pos[est_month == 1].eq(0).all()
    pnl = pair_pnl(pos, pd.Series(2.0, index=idx), 0.79)
    assert pnl.net[est_month == 3].iloc[0] == pytest.approx(2.0 - 0.79)


def test_tail_features_use_only_d2_or_earlier():
    from src.features.node_spread import tail_features
    P = _panel(days=40, seed=3)
    T1 = tail_features(P, ["A.N1"])
    # perturb the target day and D-1 RT: no tail feature for that day may change
    P2 = {k: v.copy() for k, v in P.items()}
    est = P2["lmp_rt"].index.tz_convert("EST")
    day = est.normalize().tz_localize(None)
    D = day.unique()[30]
    hit = (day == D) | (day == D - pd.Timedelta(days=1))
    P2["lmp_rt"].loc[hit] += 500.0
    P2["congestion_rt"].loc[hit] += 500.0
    # DA of day D also must not matter (DA of D-1 may, for hub_da_dmax_d1)
    P2["lmp_da"].loc[day == D] += 500.0
    T2 = tail_features(P2, ["A.N1"])
    rows = T1.index.get_level_values(0).tz_convert("EST").normalize().tz_localize(None) == D
    pd.testing.assert_frame_equal(T1[rows], T2[rows])
