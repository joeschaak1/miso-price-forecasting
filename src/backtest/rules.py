"""Enforceable backtest rules: decision time (no look-ahead) and virtual trading costs.

See docs/backtest_rules.md for sources and reasoning.

Key facts:
- The MISO DA market closes at 10:30 Eastern *Prevailing* Time on D-1 (wall clock, follows DST),
  while MISO market data is in EST all year. In summer the close is 09:30 EST.
- We decide at 10:00 EPT (a 30-minute buffer). Nothing timestamped after that may be a feature.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time

import numpy as np
import pandas as pd

ET = "America/New_York"  # Eastern Prevailing Time (EST/EDT)
MISO_TZ = "EST"          # MISO market time, fixed UTC-5
DA_CLOSE_EPT = time(10, 30)
DECISION_EPT = time(10, 0)


def _ept_on_previous_day(operating_day, at: time) -> pd.Timestamp:
    d = pd.Timestamp(operating_day).normalize().tz_localize(None) - pd.Timedelta(days=1)
    return pd.Timestamp.combine(d.date(), at).tz_localize(ET).tz_convert("UTC")


def da_close_utc(operating_day) -> pd.Timestamp:
    """DA market close for operating day D: 10:30 EPT on D-1, in UTC."""
    return _ept_on_previous_day(operating_day, DA_CLOSE_EPT)


def decision_time_utc(operating_day) -> pd.Timestamp:
    """Information cutoff used by backtests: 10:00 EPT on D-1, in UTC."""
    return _ept_on_previous_day(operating_day, DECISION_EPT)


def operating_day(interval_start_utc: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """MISO operating day (EST calendar date) of each hour."""
    s = pd.Series(interval_start_utc)
    return s.dt.tz_convert(MISO_TZ).dt.normalize().dt.tz_localize(None)


def decision_times(interval_start_utc: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Decision time (UTC) for the operating day of each hour, vectorised."""
    days = operating_day(interval_start_utc)
    uniq = {d: decision_time_utc(d) for d in days.unique()}
    return days.map(uniq)


def assert_no_lookahead(feature_time_utc: pd.Series, target_interval_start_utc: pd.Series) -> None:
    """Raise if any feature was observed after the decision time for its target hour."""
    dec = decision_times(pd.Series(target_interval_start_utc).reset_index(drop=True))
    late = pd.Series(feature_time_utc).reset_index(drop=True) > dec
    if late.any():
        i = int(np.flatnonzero(late.to_numpy())[0])
        raise ValueError(f"{late.sum()} feature rows observed after decision time; first: feature at "
                         f"{feature_time_utc.iloc[i]} for target hour {target_interval_start_utc.iloc[i]} "
                         f"(decision {dec.iloc[i]})")


@dataclass(frozen=True)
class Costs:
    """All-in $/MWh charged per cleared MWh, by side."""
    inc: float  # virtual supply: Schedule 17 + Schedule 24 + RT RSG (DDC) [+ CMC]
    dec: float  # virtual demand: Schedule 17 + Schedule 24 + DA RSG distribution [+ CMC]


S17, S24 = 0.10, 0.02
COSTS = {
    "low": Costs(inc=S17 + S24 + 0.16, dec=S17 + S24 + 0.01),
    "base": Costs(inc=S17 + S24 + 0.50, dec=S17 + S24 + 0.05),
    "stress": Costs(inc=S17 + S24 + 2.00 + 0.50, dec=S17 + S24 + 0.25 + 0.50),
}


# Cost of one balanced pair (1 MWh inc at one node + 1 MWh dec at another), if RT RSG (DDC) is assessed on the asset owner's
# *net* hourly virtual deviation. Reading of MISO's Market Settlements 5-Minute Calculation Guide (MS-OP-029-r53, draft, Apr 2025),
# section D.14.6: DDC_NDL_VIRT_VOL = -(DA_VSCHD_Seller + DA_VSCHD_Buyer) enters a summed, MAX(.,0)-floored net deviation; the
# IMM also describes DDC as assessed to "net virtual supply". Not verified against settled bills. What still applies:
#   both legs: Schedule 17 + 24; the dec leg: DA RSG distribution (netted only at the same node);
#   stress adds the location-specific CMC (netted by asset owner by commercial pricing node, so not across the pair) on one leg.
PAIR_COSTS_NETTED = {
    "base": 2 * (S17 + S24) + 0.05,
    "stress": 2 * (S17 + S24) + 0.25 + 0.50,
}


def virtual_pnl(da_lmp, rt_lmp, position_mw, scenario: str = "base") -> np.ndarray:
    """Net P&L ($) per hour of a price-taking virtual position.

    position_mw > 0: virtual supply (inc), earns DA - RT.
    position_mw < 0: virtual demand (dec), earns RT - DA.
    Costs are charged on |position| at the side's all-in rate, regardless of profit.
    """
    c = COSTS[scenario]
    da, rt, q = (np.asarray(x, dtype=float) for x in (da_lmp, rt_lmp, position_mw))
    gross = q * (da - rt)
    cost = np.where(q > 0, c.inc, c.dec) * np.abs(q)
    return gross - cost


# Real-time RSG cost borne by virtual supply, annual market-wide average ($/MWh), as reported by the IMM (Potomac Economics)
# in each year's State of the Market report ("after adjusting for the real-time RSG [DDC] ... averaged $X per MWh").
# 2016 and 2019 were not found and are filled from neighbouring years (flagged). 2026 is unknown; the IMM reported Winter 2026
# RT RSG up more than tenfold year over year, so the project's base value (0.50) is used. Sources: docs/backtest_rules.md.
IMM_RT_RSG_BY_YEAR = {2016: 0.52, 2017: 0.52, 2018: 0.64, 2019: 0.42, 2020: 0.20, 2021: 1.31, 2022: 0.99,
                      2023: 0.16, 2024: 0.11, 2025: 0.16, 2026: 0.50}
IMM_RT_RSG_FILLED = {2016, 2019, 2026}


def inc_cost_by_year(years, rsg_multiplier: float = 1.0, cmc: float = 0.0) -> np.ndarray:
    """All-in inc cost per MWh using the year's IMM-reported RT RSG rate: S17 + S24 + multiplier x RSG + CMC."""
    return np.array([S17 + S24 + rsg_multiplier * IMM_RT_RSG_BY_YEAR[int(y)] + cmc for y in years])
