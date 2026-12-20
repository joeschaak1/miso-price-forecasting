import numpy as np
import pandas as pd
import pytest

from src.backtest import rules


@pytest.mark.parametrize("op_day, close_utc, decision_utc", [
    ("2026-01-15", "2026-01-14 15:30", "2026-01-14 15:00"),  # winter: 10:30 EST
    ("2026-07-15", "2026-07-14 14:30", "2026-07-14 14:00"),  # summer: 10:30 EDT = 09:30 EST
    ("2026-03-09", "2026-03-08 14:30", "2026-03-08 14:00"),  # D-1 is spring-forward Sunday (EDT from 02:00)
    ("2026-11-02", "2026-11-01 15:30", "2026-11-01 15:00"),  # D-1 is fall-back Sunday (EST from 02:00)
])
def test_deadline_follows_prevailing_time(op_day, close_utc, decision_utc):
    assert rules.da_close_utc(op_day) == pd.Timestamp(close_utc, tz="UTC")
    assert rules.decision_time_utc(op_day) == pd.Timestamp(decision_utc, tz="UTC")


def test_operating_day_uses_est():
    # 04:30 UTC on Jan 16 is 23:30 EST on Jan 15 -> operating day Jan 15, even in summer (no DST in MISO time)
    t = pd.Series(pd.to_datetime(["2026-01-16 04:30", "2026-07-16 04:30"], utc=True))
    assert rules.operating_day(t).dt.strftime("%Y-%m-%d").tolist() == ["2026-01-15", "2026-07-15"]


def test_assert_no_lookahead():
    target = pd.Series(pd.to_datetime(["2026-07-15 05:00", "2026-07-15 05:00"], utc=True))  # HE1 of Jul 15 (EST)
    ok = pd.Series(pd.to_datetime(["2026-07-14 13:59", "2026-07-14 14:00"], utc=True))
    rules.assert_no_lookahead(ok, target)
    late = pd.Series(pd.to_datetime(["2026-07-14 13:00", "2026-07-14 14:01"], utc=True))  # 10:01 EDT
    with pytest.raises(ValueError):
        rules.assert_no_lookahead(late, target)


def test_virtual_pnl_signs_and_costs():
    # DA 30, RT 20: inc of 10 MW earns 100 gross, dec of 10 MW loses 100 gross
    pnl = rules.virtual_pnl([30, 30, 30], [20, 20, 20], [10, -10, 0], "base")
    c = rules.COSTS["base"]
    np.testing.assert_allclose(pnl, [100 - 10 * c.inc, -100 - 10 * c.dec, 0.0])
    assert rules.COSTS["stress"].inc > rules.COSTS["base"].inc > rules.COSTS["low"].inc


def test_inc_cost_by_year_uses_imm_rates():
    c = rules.inc_cost_by_year([2021, 2024], rsg_multiplier=1.0)
    np.testing.assert_allclose(c, [rules.S17 + rules.S24 + 1.31, rules.S17 + rules.S24 + 0.11])
    c3 = rules.inc_cost_by_year([2021], rsg_multiplier=3.0, cmc=0.5)
    np.testing.assert_allclose(c3, [rules.S17 + rules.S24 + 3 * 1.31 + 0.5])
    assert set(rules.IMM_RT_RSG_BY_YEAR) >= set(range(2016, 2027))
