"""Physics-based wind power from HRRR 80 m winds: hub-height adjustment plus a smoothed plant power curve, aggregated by region.

Per generator g at hour t:
    s_hub = s80 * (hub_g / 80) ** ALPHA                     power-law shear, ALPHA = 1/7 (neutral)
    p     = cap_g * LOSS * curve(speed_scale * s_hub / v_rated_g * V_RATED_REF)
- curve: a normalised power curve for a modern 2-3 MW turbine (cut-in 3 m/s, rated V_RATED_REF = 12 m/s,
  cut-out 25 m/s). It is smoothed by Gaussian averaging over speed (sigma 1.5 m/s) to mimic spatial spread within a
  farm, which turns a turbine curve into a plant curve.
- v_rated_g = 1.5 x the EIA-860 design wind speed (the site's IEC class mean), clipped to 10.5-13.5 m/s.
  Low-wind-class turbines have larger rotors and reach rated power at lower speeds (heuristic).
- LOSS = 0.88: wakes, electrical losses, availability.
- speed_scale: 1.0 for the raw physics model. Calibration fits it (and a multiplicative capacity factor) per region.
- Only generators online by the forecast date count. Plants that came online after the 2025 EIA-860 vintage are missing;
  retirements before 2025 are excluded.
Not modelled yet: icing (needs temperature and humidity), stability-dependent shear, curtailment. The target is *potential*
output, like MISO's forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.hrrr import INDEX, OUT as HRRR_DIR
from src.data.miso_wind import PROCESSED

ALPHA = 1 / 7
LOSS = 0.88
V_RATED_REF = 12.0
_V = np.array([0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 25, 25.01, 40], dtype=float)
_P = np.array([0, 0, .03, .08, .15, .25, .38, .53, .69, .83, .93, 1.0, 1.0, 0, 0])


def _plant_curve(sigma: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    v = np.linspace(0, 40, 801)
    p = np.interp(v, _V, _P)
    k = np.exp(-0.5 * ((v[:, None] - v[None, :]) / sigma) ** 2)
    return v, (k * p[None, :]).sum(1) / k.sum(1)


CURVE_V, CURVE_P = _plant_curve()


def curve(v: np.ndarray) -> np.ndarray:
    return np.interp(v, CURVE_V, CURVE_P)


def load_hrrr_points(days=None) -> pd.DataFrame:
    files = sorted(HRRR_DIR.glob("*.parquet"))
    if days is not None:
        keep = {f"{pd.Timestamp(d):%Y%m%d}" for d in days}
        files = [f for f in files if f.stem in keep]
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d["s80"] = np.hypot(d.u80, d.v80)
    return d


def fleet_with_points() -> pd.DataFrame:
    """Fleet table plus each generator's HRRR point (nearest grid cell, as in src/data/hrrr.py)."""
    from scipy.spatial import cKDTree

    fleet = pd.read_parquet(PROCESSED / "miso_wind_fleet.parquet")
    idx = pd.read_parquet(INDEX)

    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]

    _, j = cKDTree(xyz(idx.lat.to_numpy(), idx.lon.to_numpy())).query(xyz(fleet.lat.to_numpy(), fleet.lon.to_numpy()))
    fleet["point"] = idx.point.to_numpy()[j]
    fleet["hub_height_m"] = fleet["hub_height_m"].fillna(80.0)
    fleet["v_rated"] = (1.5 * fleet["design_wind_speed_ms"].fillna(8.0)).clip(10.5, 13.5)
    return fleet


def regional_power(points: pd.DataFrame, fleet: pd.DataFrame, speed_scale: dict | float = 1.0) -> pd.DataFrame:
    """Hourly physics-model output (MW) by region, plus 'MISO' total. Index: valid_time_utc."""
    s = points.pivot(index="valid_time_utc", columns="point", values="s80")
    out = {}
    t = s.index.tz_convert(None)
    for region, g in fleet.groupby("region"):
        a = speed_scale.get(region, 1.0) if isinstance(speed_scale, dict) else speed_scale
        sp = s[g.point.to_numpy()].to_numpy()                                  # hours x generators
        shub = sp * (g.hub_height_m.to_numpy() / 80.0) ** ALPHA * a
        cf = curve(shub / g.v_rated.to_numpy() * V_RATED_REF)
        online = (g.online.to_numpy()[None, :] <= t.to_numpy()[:, None])
        out[region] = (cf * online * g.capacity_mw.to_numpy()).sum(1) * LOSS
    r = pd.DataFrame(out, index=s.index)
    r["MISO"] = r.sum(axis=1)
    return r


def fit_region_calibration(phys_raw_speed: pd.DataFrame, actual: pd.Series, fleet_r: pd.DataFrame,
                           points: pd.DataFrame, scales=np.linspace(0.8, 1.2, 41)) -> tuple[float, float]:
    """Grid-search a speed scale, then least-squares a multiplicative factor, minimising squared error on training hours."""
    best = (np.inf, 1.0, 1.0)
    common = actual.dropna().index
    for a in scales:
        p = regional_power(points, fleet_r, a)[fleet_r.region.iat[0]].reindex(common)
        m = p.notna()
        k = float((p[m] * actual[common][m]).sum() / (p[m] ** 2).sum())
        sse = float(((k * p[m] - actual[common][m]) ** 2).sum())
        if sse < best[0]:
            best = (sse, a, k)
    return best[1], best[2]
