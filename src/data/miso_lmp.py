"""Download and cache MISO hourly LMPs (day-ahead ex-post and real-time final).

Caching strategy
----------------
MISO publishes one CSV per operating day per market containing *every* CPnode.
We cache each day's full file to ``data/raw/lmp/<market>/<YYYY-MM-DD>.parquet``
so later work (nodal shift-factor estimation, Phase 1 step 5) reuses the same
downloads. Hub-level series are then extracted from the cache.

Time handling
-------------
MISO market time is EST (UTC-5) all year, no DST. gridstatus returns tz-aware
EST timestamps where ``Interval Start`` is the start of the hour (so HE1 ->
00:00-01:00 EST). We store ``interval_start_utc`` as the canonical key and keep
``interval_start_est`` for readability. Every operating day has exactly 24 hours.

Usage
-----
    python -m src.data.miso_lmp --start 2024-12-01 --end 2026-11-30
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# The python.org macOS build ships without a CA store; use certifi's bundle so
# TLS verification stays ON. Must be set before any HTTPS request.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:  # pragma: no cover
    pass

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "lmp"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MARKETS = {
    "da": "DAY_AHEAD_HOURLY",  # DA ex-post hourly LMPs
    "rt": "REAL_TIME_HOURLY_FINAL",  # RT final hourly (avg of 5-min) LMPs
}
MISO_TZ = "EST"  # fixed UTC-5, MISO market time
HUB = "MINN.HUB"

log = logging.getLogger(__name__)


def _cache_path(market_key: str, day: pd.Timestamp) -> Path:
    return RAW_DIR / market_key / f"{day:%Y-%m-%d}.parquet"


def to_utc_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a gridstatus LMP frame to the project schema (UTC keys)."""
    start = pd.to_datetime(df["Interval Start"])
    if start.dt.tz is None:
        raise ValueError("Expected tz-aware Interval Start from gridstatus")
    out = pd.DataFrame(
        {
            "interval_start_utc": start.dt.tz_convert("UTC"),
            "interval_start_est": start.dt.tz_convert(MISO_TZ),
            "location": df["Location"].astype(str),
            "location_type": df["Location Type"].astype(str),
            "lmp": df["LMP"].astype("float64"),
            "energy": df["Energy"].astype("float64"),
            "congestion": df["Congestion"].astype("float64"),
            "loss": df["Loss"].astype("float64"),
        }
    )
    return out.reset_index(drop=True)


def fetch_day(market_key: str, day: pd.Timestamp, retries: int = 4) -> Path:
    """Download one operating day (all nodes) for a market, caching to parquet."""
    import gridstatus  # imported lazily so tests don't need network setup

    path = _cache_path(market_key, day)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            raw = gridstatus.MISO().get_lmp(
                date=day.strftime("%Y-%m-%d"), market=MARKETS[market_key], locations="ALL"
            )
            df = to_utc_frame(raw)
            tmp = path.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.rename(path)  # atomic: no half-written cache files
            return path
        except Exception as e:  # network hiccups, 5xx, etc.
            last_err = e
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed {market_key} {day:%Y-%m-%d}: {last_err}")


def fetch_range(start: str, end: str, markets=("da", "rt"), workers: int = 4) -> list[str]:
    """Fetch all days in [start, end] inclusive. Returns list of failures."""
    days = pd.date_range(start, end, freq="D")
    jobs = [(m, d) for m in markets for d in days if not _cache_path(m, d).exists()]
    log.info("%d days x %d markets; %d to download", len(days), len(markets), len(jobs))
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_day, m, d): (m, d) for m, d in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            m, d = futs[f]
            try:
                f.result()
            except Exception as e:
                failures.append(f"{m} {d:%Y-%m-%d}: {e}")
                log.warning("FAILED %s %s: %s", m, d.date(), e)
            if i % 100 == 0:
                log.info("%d/%d done", i, len(jobs))
    return failures


def load_location(market_key: str, location: str, start: str, end: str) -> pd.DataFrame:
    """Load one location's hourly series from the daily cache."""
    days = pd.date_range(start, end, freq="D")
    frames = []
    for d in days:
        p = _cache_path(market_key, d)
        if not p.exists():
            raise FileNotFoundError(f"Missing cache file {p}; run fetch_range first")
        frames.append(pd.read_parquet(p, filters=[("location", "==", location)]))
    return pd.concat(frames, ignore_index=True).sort_values("interval_start_utc")


def build_hub_spread(location: str = HUB, start: str = "2024-12-01", end: str = "2026-11-30") -> pd.DataFrame:
    """Join DA and RT for one location and compute the DA-RT spread.

    spread = DA LMP - RT LMP. A virtual *increment* (virtual supply sold DA,
    bought back RT) earns +spread; a virtual *decrement* (virtual demand) earns
    -spread, before fees.
    """
    da = load_location("da", location, start, end)
    rt = load_location("rt", location, start, end)
    cols = ["lmp", "energy", "congestion", "loss"]
    df = da[["interval_start_utc", "interval_start_est", *cols]].merge(
        rt[["interval_start_utc", *cols]],
        on="interval_start_utc",
        suffixes=("_da", "_rt"),
        how="outer",
        validate="one_to_one",
    )
    for c in cols:
        df[f"{c}_spread"] = df[f"{c}_da"] - df[f"{c}_rt"]
    df = df.rename(columns={"lmp_spread": "spread"})
    df.insert(1, "location", location)
    df["interval_start_est"] = df["interval_start_utc"].dt.tz_convert(MISO_TZ)
    return df.sort_values("interval_start_utc").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2024-12-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--location", default=HUB)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("gridstatus").setLevel(logging.WARNING)

    failures = fetch_range(args.start, args.end, workers=args.workers)
    if failures:
        log.error("%d failures:\n%s", len(failures), "\n".join(failures))
        raise SystemExit(1)

    df = build_hub_spread(args.location, args.start, args.end)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / f"{args.location.replace('.', '_').lower()}_da_rt_hourly.parquet"
    df.to_parquet(out, index=False)
    log.info("Wrote %s (%d rows)", out, len(df))


if __name__ == "__main__":
    main()
