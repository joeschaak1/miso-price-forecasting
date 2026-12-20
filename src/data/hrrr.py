"""HRRR 80 m wind forecasts at MISO wind-farm locations, fetched by byte range and reduced to points on the fly.

Leakage-safe run choice: for operating day D (00-24 EST = 05 UTC D to 05 UTC D+1) use the **06z run of D-1**,
forecast hours f23-f46. These files are posted on AWS by ~07:45 UTC on D-1, more than 6 h before the
decision time (10:00 EPT = 14:00/15:00 UTC). The 12z run's long leads post ~13:45 UTC, too close in summer.

Source: NOAA HRRR on AWS Open Data (https://noaa-hrrr-bdp-pds.s3.amazonaws.com), no account needed.
For each forecast hour we read the .idx inventory, then download only the bytes of the
'UGRD:80 m above ground' and 'VGRD:80 m above ground' messages (~2.5 MB, adjacent in the file). We decode them in
memory with eccodes and keep the grid points nearest each wind farm. Nothing but the point values touches the disk.

Output: data/raw/hrrr_points/{YYYYMMDD}.parquet (operating day D), columns:
    valid_time_utc, fhr, point, u80, v80
where `point` indexes data/processed/hrrr_points_index.parquet (grid cell -> lat/lon).

Usage:
    python -m src.data.hrrr --days 2025-01-01:2025-01-31 2025-04-01:2025-04-30 --workers 6
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:  # pragma: no cover
    pass

import numpy as np
import pandas as pd

from src.data.miso_wind import PROCESSED, RAW

BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
RUN_HOUR = 6
FHRS = range(23, 47)  # 06z D-1 + 23 h = 05 UTC D (HE1 EST) ... +46 h = 04 UTC D+1 (HE24)
FIELDS = ("UGRD:80 m above ground", "VGRD:80 m above ground")
OUT = RAW / "hrrr_points"
INDEX = PROCESSED / "hrrr_points_index.parquet"
log = logging.getLogger(__name__)


def run_for_operating_day(day) -> pd.Timestamp:
    d = pd.Timestamp(day).normalize()
    return (d - pd.Timedelta(days=1)).tz_localize("UTC") + pd.Timedelta(hours=RUN_HOUR)


def grib_url(run: pd.Timestamp, fhr: int) -> str:
    return f"{BASE}/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{fhr:02d}.grib2"


def _get(url: str, rng: tuple[int, int] | None = None, retries: int = 5) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
    for k in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            time.sleep(2 ** k)
        except Exception:
            time.sleep(2 ** k)
    raise RuntimeError(f"failed: {url} {rng}")


def byte_range(idx_text: str, fields=FIELDS) -> tuple[int, int]:
    """Smallest contiguous byte range covering all `fields` messages, from a wgrib2-style .idx inventory."""
    lines = [ln.split(":") for ln in idx_text.strip().splitlines()]
    starts = [int(p[1]) for p in lines]
    want = [i for i, p in enumerate(lines) if ":".join(p[3:5]) in fields]
    if len(want) != len(fields):
        raise ValueError(f"fields not found in inventory: {fields}")
    first, last = min(want), max(want)
    end = starts[last + 1] - 1 if last + 1 < len(starts) else ""
    return starts[first], end


def decode(buf: bytes) -> dict[str, np.ndarray]:
    """Decode concatenated GRIB2 messages -> {shortName: values (flattened)}."""
    import eccodes

    out, pos = {}, 0
    while pos < len(buf):
        start = buf.find(b"GRIB", pos)
        if start < 0:
            break
        length = int.from_bytes(buf[start + 8:start + 16], "big")  # GRIB2 section 0 total length
        h = eccodes.codes_new_from_message(buf[start:start + length])
        try:
            out[eccodes.codes_get(h, "shortName")] = eccodes.codes_get_values(h)
        finally:
            eccodes.codes_release(h)
        pos = start + length
    return out


def grid_latlon(run: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    import eccodes

    url = grib_url(run, FHRS[0])
    a, b = byte_range(_get(url + ".idx").decode(), FIELDS[:1])
    buf = _get(url, (a, b))
    h = eccodes.codes_new_from_message(buf[buf.find(b"GRIB"):])
    try:
        lat, lon = eccodes.codes_get_array(h, "latitudes"), eccodes.codes_get_array(h, "longitudes")
    finally:
        eccodes.codes_release(h)
    return lat, np.where(lon > 180, lon - 360, lon)


def build_point_index(fleet: pd.DataFrame, run: pd.Timestamp) -> pd.DataFrame:
    """Nearest HRRR grid cell for each generator (3-D unit-vector KD-tree, about 3 km grid)."""
    from scipy.spatial import cKDTree

    lat, lon = grid_latlon(run)

    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]

    dist, cell = cKDTree(xyz(lat, lon)).query(xyz(fleet.lat.to_numpy(), fleet.lon.to_numpy()))
    cells = np.unique(cell)
    idx = pd.DataFrame({"point": np.arange(len(cells)), "grid_cell": cells, "lat": lat[cells], "lon": lon[cells]})
    km = dist * 6371
    log.info("%d generators -> %d grid cells; max snap distance %.1f km", len(fleet), len(cells), km.max())
    return idx


def fetch_day(day, cells: np.ndarray, workers: int = 6) -> pd.DataFrame:
    run = run_for_operating_day(day)

    def one(fhr):
        url = grib_url(run, fhr)
        rng = byte_range(_get(url + ".idx").decode())
        v = decode(_get(url, rng))
        u80, v80 = v.get("u", v.get("80u")), v.get("v", v.get("80v"))
        if u80 is None or v80 is None:
            raise KeyError(f"unexpected shortNames {list(v)} in {url}")
        return pd.DataFrame({"valid_time_utc": run + pd.Timedelta(hours=fhr), "fhr": fhr,
                             "point": np.arange(len(cells)), "u80": u80[cells].astype("float32"),
                             "v80": v80[cells].astype("float32")})

    with ThreadPoolExecutor(workers) as ex:
        return pd.concat(list(ex.map(one, FHRS)), ignore_index=True)


def parse_days(specs: list[str]) -> list[pd.Timestamp]:
    days = []
    for s in specs:
        a, _, b = s.partition(":")
        days += list(pd.date_range(a, b or a))
    return days


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", required=True, help="YYYY-MM-DD or YYYY-MM-DD:YYYY-MM-DD (operating days)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    days = parse_days(args.days)
    if INDEX.exists():
        idx = pd.read_parquet(INDEX)
    else:
        fleet = pd.read_parquet(PROCESSED / "miso_wind_fleet.parquet")
        idx = build_point_index(fleet, run_for_operating_day(days[0]))
        idx.to_parquet(INDEX, index=False)
    cells = idx.grid_cell.to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), 0
    for d in days:
        path = OUT / f"{d:%Y%m%d}.parquet"
        if path.exists():
            continue
        try:
            fetch_day(d, cells, args.workers).to_parquet(path, index=False)
            done += 1
            log.info("%s done (%d new, %.0f s/day)", d.date(), done, (time.time() - t0) / done)
        except Exception as e:
            log.warning("%s failed: %s", d.date(), e)


if __name__ == "__main__":
    main()
