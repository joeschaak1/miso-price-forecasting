import numpy as np
import pandas as pd
import pytest

import src.models.structural_congestion as sc
from src.features.node_spread import check_no_lookahead


def _synthetic(days=120, seed=0):
    hours = pd.date_range("2025-01-01 05:00", periods=24 * days, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    true = pd.DataFrame({"n1": [0.5, -0.2], "n2": [0.1, 0.4]}, index=["EL:A", "EL:B"])
    rows = []
    for el, cid in [("EL:A", 1), ("EL:B", 2)]:
        bind = rng.random(len(hours)) < 0.3
        mu = np.where(bind, -rng.gamma(2, 20, len(hours)), 0.0)
        rows.append(pd.DataFrame({"interval_start_utc": hours, "constraint_id": cid, "mu": mu, "key": f"ID:{cid}", "element": el}))
    mu = pd.concat(rows)
    mu = mu[mu.mu != 0]
    M = sc.element_mu(mu, hours)
    Y = pd.DataFrame(M[true.index].to_numpy() @ true.to_numpy(), index=hours, columns=true.columns)
    return hours, mu, M, Y, true


def test_fit_dsf_recovers_shift_factors():
    hours, mu, M, Y, true = _synthetic()
    dsf = sc.fit_dsf(mu, Y, hours[-1] + pd.Timedelta(hours=1), days=120)
    np.testing.assert_allclose(dsf.loc[true.index, true.columns].to_numpy(), true.to_numpy(), atol=0.03)


def test_element_features_are_known_before_decision():
    hours, mu, M, Y, true = _synthetic(days=30)
    wind = pd.DataFrame({"wind_fc_north": 1.0}, index=hours)
    F = sc.element_features(M, M * 0, list(M.columns), wind)
    check_no_lookahead(F)
    t = hours[24 * 10 + 5]
    assert F.loc[(t, "EL:A"), "da_d1"] == pytest.approx(M.loc[t - pd.Timedelta(hours=24), "EL:A"])
    assert F.loc[(t, "EL:A"), "target"] == pytest.approx(M.loc[t, "EL:A"])
