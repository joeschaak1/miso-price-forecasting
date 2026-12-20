"""Offline tests for constraint-file parsing conventions."""
import pandas as pd
import pytest

from src.data import miso_constraints as mc

D = pd.Series(pd.to_datetime(["2025-06-10"] * 3))


def test_parse_money_accounting_format():
    s = pd.Series(["($41.94)", "$12.00", "($1,234.50)", " (0.10) "])
    assert mc.parse_money(s).tolist() == [-41.94, 12.0, -1234.5, -0.1]


def test_da_hour_ending_to_utc():
    out = mc.da_interval_start(D, pd.Series([" 01", "12", "24"]))
    # HE1 starts 00:00 EST = 05:00 UTC; HE24 starts 23:00 EST = 04:00 UTC next day
    assert out.tolist() == [pd.Timestamp(x, tz="UTC") for x in
                            ["2025-06-10 05:00", "2025-06-10 16:00", "2025-06-11 04:00"]]


def test_da_rejects_bad_hour():
    with pytest.raises(ValueError):
        mc.da_interval_start(D[:1], pd.Series(["25"]))


def test_rt_interval_ending_and_midnight_label():
    out = mc.rt_interval_start(D, pd.Series(["00:05", "12:00", "00:00"]))
    # "00:05" ends 00:05 -> starts 00:00 EST; "00:00" is 24:00 -> starts 23:55 EST same market date
    assert out.tolist() == [pd.Timestamp(x, tz="UTC") for x in
                            ["2025-06-10 05:00", "2025-06-10 16:55", "2025-06-11 04:55"]]


def test_rt_hourly_mean_counts_nonbinding_as_zero():
    t = pd.date_range("2025-06-10 05:00", periods=3, freq="5min", tz="UTC")
    rt5 = pd.DataFrame({"interval_start_utc": t, "constraint_id": 1,
                        "shadow_price": [-12.0, -24.0, -36.0], "at_penalty": False})
    h = mc.rt_to_hourly(rt5)
    assert len(h) == 1 and h["n_intervals"].iat[0] == 3
    assert h["shadow_price"].iat[0] == pytest.approx(-72.0 / 12)


def test_parse_branch():
    x = mc.parse_branch(pd.Series(["XRDS XRDSGRANC11_1 1 (LN/NSP/NSP)", "OVER X345 XFMR_1_345 (XF/AMMO/*)"]))
    assert x.values.tolist() == [["LN", "NSP", "NSP"], ["XF", "AMMO", "*"]]


def test_canonical_ids_repair_and_surrogate():
    branch = pd.Series(["A (LN/NSP/NSP)"] * 4 + ["B (LN/NSP/NSP)"] * 2)
    cont = pd.Series(["X"] * 4 + ["Y"] * 2)
    raw = pd.Series(["123", "123", "5663514387", "0", None, None])
    ids = mc.canonical_ids(raw, branch, cont)
    assert ids.tolist()[:4] == [123] * 4          # bad IDs mapped to the valid ID of the same constraint
    assert ids.iat[4] < 0 and ids.iat[4] == ids.iat[5]  # no valid ID anywhere: stable negative surrogate


def test_canonical_ids_does_not_mutate_input():
    raw = pd.Series([123.0, 0.0])
    mc.canonical_ids(raw, pd.Series(["A", "A"]), pd.Series(["X", "X"]))
    assert raw.tolist() == [123.0, 0.0]
