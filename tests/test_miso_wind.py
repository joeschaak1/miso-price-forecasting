import pandas as pd

from src.data.miso_wind import he_to_utc, parse_eia930
from src.features.wind import asof_forecast


def test_he_to_utc_is_est_year_round():
    d = pd.Series(pd.to_datetime(["2026-01-15", "2026-07-15"]))
    he = pd.Series([1, 24])
    # HE1 = 00:00-01:00 EST = 05:00 UTC; HE24 = 23:00 EST = 04:00 UTC next day (no DST shift in summer)
    assert he_to_utc(d, he).tolist() == [pd.Timestamp("2026-01-15 05:00", tz="UTC"),
                                         pd.Timestamp("2026-07-16 04:00", tz="UTC")]


def _fc(rows):
    return pd.DataFrame(rows, columns=["interval_start_utc", "region", "issue_time_utc", "forecast_mw"]).assign(
        interval_start_utc=lambda d: pd.to_datetime(d.interval_start_utc, utc=True),
        issue_time_utc=lambda d: pd.to_datetime(d.issue_time_utc, utc=True))


def test_asof_uses_latest_issue_before_decision():
    # target: HE1 of 2026-07-15 (05:00 UTC); decision = 2026-07-14 10:00 EDT = 14:00 UTC
    t = "2026-07-15 05:00"
    out = asof_forecast(_fc([
        (t, "MISO", "2026-07-12 23:40", 1.0),  # D-3 file
        (t, "MISO", "2026-07-13 23:40", 2.0),  # D-2 file -> chosen
        (t, "MISO", "2026-07-14 23:40", 3.0),  # D-1 file, issued after the DA close: must not be used
    ]))
    assert out.forecast_mw.tolist() == [2.0]
    assert round(out.lead_h.iat[0], 2) == round((pd.Timestamp("2026-07-15 05:00") - pd.Timestamp("2026-07-13 23:40")).total_seconds() / 3600, 2)


def test_asof_falls_back_when_file_reposted_late():
    t = "2026-07-15 05:00"
    out = asof_forecast(_fc([
        (t, "MISO", "2026-07-12 23:40", 1.0),
        (t, "MISO", "2026-07-14 15:05", 2.0),  # D-2 file re-posted at 11:05 EDT on D-1, after decision
    ]))
    assert out.forecast_mw.tolist() == [1.0]


def test_parse_eia930_handles_both_schemas(tmp_path):
    old = tmp_path / "old.csv"
    old.write_text('"Balancing Authority","UTC Time at End of Hour","Net Generation (MW) from Wind","Net Generation (MW) from Wind (Adjusted)"\n'
                   'MISO,01/01/2024 6:00:00 AM,"1,000","1,100"\nPJM,01/01/2024 6:00:00 AM,5,5\n')
    new = tmp_path / "new.csv"
    new.write_text('"Balancing Authority","UTC Time at End of Hour",'
                   '"Net Generation (MW) from Wind without Integrated Battery Storage (Adjusted)",'
                   '"Net Generation (MW) from Wind with Integrated Battery Storage (Adjusted)"\n'
                   'MISO,07/01/2026 6:00:00 AM,"2,000",50\n')
    a, b = parse_eia930(old), parse_eia930(new)
    assert a.wind_mw_eia.tolist() == [1100.0] and a.interval_start_utc.iat[0] == pd.Timestamp("2024-01-01 05:00", tz="UTC")
    assert b.wind_mw_eia.tolist() == [2050.0]
