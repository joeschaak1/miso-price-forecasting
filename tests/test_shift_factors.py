"""Synthetic tests: known shift factors must be recovered."""
import numpy as np
import pandas as pd
import pytest

from src.models import shift_factors as sf

HOURS = pd.date_range("2025-01-01 05:00", periods=24 * 60, freq="h", tz="UTC")


def _synthetic(seed=0, n_con=8, n_nodes=3, p_bind=0.2):
    rng = np.random.default_rng(seed)
    SF = rng.uniform(-0.5, 0.5, (n_con, n_nodes))
    rows = []
    for k in range(n_con):
        bind = rng.random(len(HOURS)) < p_bind
        for t in HOURS[bind]:
            rows.append((t, f"ID:{k}", f"EL:{k // 2}", -rng.gamma(2, 30)))  # pairs of IDs share an element
    mu = pd.DataFrame(rows, columns=["interval_start_utc", "key", "element", "mu"])
    d = sf.build_design(mu, HOURS, "id")
    Y = d.X @ SF[[int(c.split(":")[1]) for c in d.columns]]
    return mu, pd.DataFrame(Y, index=HOURS), SF, d


def test_exact_recovery_without_intercept():
    mu, Y, SF, d = _synthetic()
    B = sf.fit_ridge(d.X, Y.to_numpy(), 1e-8, d.penalty_scale)
    est = pd.DataFrame(B, index=d.columns)
    for k in range(SF.shape[0]):
        np.testing.assert_allclose(est.loc[f"ID:{k}"], SF[k], atol=1e-6)
    assert np.allclose(d.X @ B, Y.to_numpy(), atol=1e-6)


def test_weights_and_unseen_columns():
    mu, Y, SF, d = _synthetic()
    X = d.X.tolil(); X[:, 0] = 0; X = X.tocsr()  # column never active -> coefficient exactly 0
    w = np.linspace(0.1, 1, len(HOURS))
    B = sf.fit_ridge(X, Y.to_numpy(), 1e-6, d.penalty_scale, w)
    assert np.all(B[0] == 0)


def test_hier_unseen_id_inherits_element_sf():
    # Two IDs on one element with identical SF; the second ID only binds in the test period.
    t_split = HOURS[len(HOURS) // 2]
    rng = np.random.default_rng(1)
    rows = [(t, "ID:a", "EL:x", -50.0) for t in HOURS[(HOURS < t_split) & (rng.random(len(HOURS)) < 0.3)]]
    rows += [(t, "ID:b", "EL:x", -50.0) for t in HOURS[(HOURS >= t_split) & (rng.random(len(HOURS)) < 0.3)]]
    mu = pd.DataFrame(rows, columns=["interval_start_utc", "key", "element", "mu"])
    true_sf = 0.4
    Y = pd.DataFrame({"n": sf.build_design(mu, HOURS, "id").X.sum(axis=1).A.ravel() * true_sf}, index=HOURS)
    test_start = str(t_split.tz_convert("EST").date())
    # one test block (no weekly refits), so ID:b never enters training
    pred_id, _ = sf.walk_forward(mu, Y, "id", 1.0, 25, test_start, test_days=60)
    pred_h, _ = sf.walk_forward(mu, Y, "hier", 1.0, 25, test_start, test_days=60, element_penalty=0.01)
    m = pred_h["n"].notna() & (Y["n"] != 0)
    assert np.allclose(pred_id.loc[m, "n"], 0)                                # 'id' cannot price the new ID
    assert np.allclose(pred_h.loc[m, "n"], Y.loc[m, "n"], rtol=0.05)          # 'hier' borrows the element SF


def test_transfer_shares_columns():
    mu, Y, SF, d = _synthetic()
    mu_rt = mu.sample(frac=0.5, random_state=0)
    Y_rt = pd.DataFrame(sf.build_design(mu_rt, HOURS, "id", columns=sf.design_columns(mu, "id")).X
                        @ SF[[int(c.split(":")[1]) for c in d.columns]], index=HOURS)
    pred, _ = sf.walk_forward(mu, Y, "id", 1e-6, 30, "2025-02-01", mu_eval=mu_rt, Y_eval=Y_rt)
    m = pred.notna().all(axis=1)
    assert np.allclose(pred[m].to_numpy(), Y_rt[m].to_numpy(), atol=1e-3)
