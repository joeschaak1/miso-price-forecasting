"""Offline tests for timestamp handling and spread construction."""
import pandas as pd
import pytest

from src.data import miso_lmp


def _gridstatus_like(day="2025-01-15", market="DAY_AHEAD_HOURLY", lmp=30.0):
    start = pd.date_range(day, periods=24, freq="h", tz="EST")
    return pd.DataFrame({
        "Time": start, "Interval Start": start, "Interval End": start + pd.Timedelta(hours=1),
        "Market": market, "Location": "MINN.HUB", "Location Type": "Hub",
        "LMP": lmp, "Energy": lmp - 1.0, "Congestion": 1.5, "Loss": -0.5,
    })


def test_est_to_utc_is_fixed_offset_year_round():
    # MISO market time is EST (UTC-5) all year: HE1 starts 05:00 UTC in Jan *and* Jul.
    for day in ["2025-01-15", "2025-07-15", "2025-03-09", "2025-11-02"]:  # incl. US DST switch days
        out = miso_lmp.to_utc_frame(_gridstatus_like(day))
        assert len(out) == 24
        assert out["interval_start_utc"].iloc[0] == pd.Timestamp(f"{day} 05:00", tz="UTC")
        assert out["interval_start_utc"].is_unique
        assert (out["interval_start_utc"].diff().dropna() == pd.Timedelta(hours=1)).all()


def test_naive_timestamps_rejected():
    df = _gridstatus_like()
    df["Interval Start"] = df["Interval Start"].dt.tz_localize(None)
    with pytest.raises(ValueError):
        miso_lmp.to_utc_frame(df)


def test_spread_sign_and_alignment(tmp_path, monkeypatch):
    monkeypatch.setattr(miso_lmp, "RAW_DIR", tmp_path)
    day = pd.Timestamp("2025-01-15")
    for key, lmp, mk in [("da", 30.0, "DAY_AHEAD_HOURLY"), ("rt", 25.0, "REAL_TIME_HOURLY_FINAL")]:
        p = miso_lmp._cache_path(key, day)
        p.parent.mkdir(parents=True)
        miso_lmp.to_utc_frame(_gridstatus_like(market=mk, lmp=lmp)).to_parquet(p)
    df = miso_lmp.build_hub_spread("MINN.HUB", "2025-01-15", "2025-01-15")
    assert len(df) == 24
    assert (df["spread"] == 5.0).all()  # DA - RT
    assert (df["interval_start_est"].dt.hour == range(24)).all()
