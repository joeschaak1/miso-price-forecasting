import numpy as np
import pandas as pd

from src.backtest.rules import decision_time_utc
from src.data.hrrr import FHRS, byte_range, run_for_operating_day
from src.models import wind_power as wp

IDX = """58:37000000:d=2026121806:TMP:80 m above ground:30 hour fcst:
59:38000000:d=2026121806:SPFH:80 m above ground:30 hour fcst:
60:38993235:d=2026121806:UGRD:80 m above ground:30 hour fcst:
61:40255260:d=2026121806:VGRD:80 m above ground:30 hour fcst:
62:41494594:d=2026121806:PRES:surface:30 hour fcst:
"""


def test_byte_range_covers_u_and_v_only():
    assert byte_range(IDX) == (38993235, 41494593)


def test_run_choice_covers_operating_day_and_precedes_decision():
    for day in ["2025-01-15", "2025-07-15"]:
        run = run_for_operating_day(day)
        valid = [run + pd.Timedelta(hours=h) for h in FHRS]
        d0 = pd.Timestamp(day).tz_localize("EST").tz_convert("UTC")
        assert valid[0] == d0 and valid[-1] == d0 + pd.Timedelta(hours=23)  # HE1..HE24 interval starts
        # run posts ~1h45m after its cycle time; must be well before the decision time
        assert run + pd.Timedelta(hours=2) < decision_time_utc(day)


def test_plant_curve_shape():
    v = np.array([0, 2, 6, 9, 12, 15, 20, 30])
    p = wp.curve(v)
    assert p[0] < 0.01 and p[1] < 0.03 and 0.1 < p[2] < 0.3 and p[5] > 0.95 and p[7] < 0.01
    assert np.all(np.diff(wp.curve(np.linspace(0, 17, 50))) >= -1e-9)  # monotone below the cut-out smoothing zone


def test_regional_power_respects_online_date_and_capacity():
    t = pd.to_datetime(["2025-01-01 05:00", "2025-03-01 05:00"], utc=True)
    pts = pd.DataFrame({"valid_time_utc": np.repeat(t, 2), "point": [0, 1, 0, 1], "s80": [30 / 2.0] * 4})
    fleet = pd.DataFrame({"region": ["North", "North"], "point": [0, 1], "capacity_mw": [100.0, 50.0],
                          "online": pd.to_datetime(["2020-01-01", "2025-02-01"]), "hub_height_m": [80.0, 80.0],
                          "v_rated": [12.0, 12.0]})
    r = wp.regional_power(pts, fleet)
    full = wp.LOSS * wp.curve(np.array([15.0]))[0]
    assert np.isclose(r["North"].iat[0], 100 * full) and np.isclose(r["North"].iat[1], 150 * full)


def test_lomo_tercile_gap_recovers_planted_signal_forward_only():
    import numpy as np, pandas as pd
    from src.models.wind_signal import lomo_tercile_gap
    idx = pd.date_range("2025-01-01", periods=24 * 90, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    sig = pd.Series(rng.normal(size=len(idx)), idx)
    spread = pd.DataFrame({f"n{i}": rng.normal(size=len(idx)) for i in range(30)}, index=idx)
    for i in range(5):
        spread[f"n{i}"] += 3 * sig
    months = pd.Index(idx.tz_convert("EST").month)
    res = lomo_tercile_gap(spread, sig, sig, months, K=5, n_boot=50, forward_only=True)
    assert 1 not in res["per_month"].index  # first month never tested
    assert res["pooled"] > 4 and res["ci95"][0] > 0
