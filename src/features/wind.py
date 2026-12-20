"""Leakage-safe wind features: MISO's wind forecast as it was known at the DA decision time.

For each target hour, take the most recent MOM forecast whose issue time is at or before the decision
time of that hour's operating day (10:00 EPT on D-1; src/backtest/rules.py). That is usually the file
dated D-2 (issued ~18:40 EST, lead 29-53 h). When that file was re-posted after the decision time
(17 of 737 days in 2024-26), it falls back to an older file, never a later one.
"""

from __future__ import annotations

import pandas as pd

from src.backtest.rules import decision_times
from src.data.miso_wind import PROCESSED


def asof_forecast(fc: pd.DataFrame) -> pd.DataFrame:
    """Latest forecast issued at or before the decision time, per (hour, region).

    fc: long table with interval_start_utc, region, issue_time_utc, forecast_mw.
    Returns the same columns plus decision_utc and lead_h (hours from issue to interval start).
    """
    fc = fc.reset_index(drop=True)
    dec = decision_times(fc["interval_start_utc"])
    ok = fc[fc["issue_time_utc"] <= dec].assign(decision_utc=dec[fc["issue_time_utc"] <= dec])
    out = (ok.sort_values("issue_time_utc").groupby(["interval_start_utc", "region"], as_index=False).tail(1)
             .sort_values(["interval_start_utc", "region"]).reset_index(drop=True))
    out["lead_h"] = (out["interval_start_utc"] - out["issue_time_utc"]).dt.total_seconds() / 3600
    return out


def wind_panel(suffix: str = "") -> pd.DataFrame:
    """Hourly panel (UTC index): as-of MISO forecast by region, EIA actual (MISO-wide), MISO actuals by region.

    Columns: fc_{North,Central,South,MISO}, lead_h, act (EIA-930 MISO wind), da_cleared_mw_{region},
    rt_gen_mw_{region} (MISO fuel mix; 2024-25 only).
    suffix="_long" reads the 2023+ rebuild (data/processed/*_long.parquet).
    """
    fc = asof_forecast(pd.read_parquet(PROCESSED / f"wind_forecast_mom{suffix}.parquet"))
    W = fc.pivot(index="interval_start_utc", columns="region", values="forecast_mw").add_prefix("fc_")
    W["lead_h"] = fc[fc.region == "MISO"].set_index("interval_start_utc")["lead_h"]
    eia = pd.read_parquet(PROCESSED / f"wind_actual_eia{suffix}.parquet").set_index("interval_start_utc")
    W = W.join(eia["wind_mw_eia"].rename("act"))
    fm = pd.read_parquet(PROCESSED / f"wind_actual_miso{suffix}.parquet")
    m = fm.pivot(index="interval_start_utc", columns="region", values=["da_cleared_mw", "rt_gen_mw"])
    m.columns = [f"{a}_{b}" for a, b in m.columns]
    return W.join(m)
