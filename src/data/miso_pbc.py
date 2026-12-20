"""MISO sub-regional power balance constraints (e.g. the North-South RDT), DA and RT.

These are NOT in the binding-constraint reports, but their shadow prices feed into the
LMP congestion component (MCC), so a shift-factor regression that omits them is
mis-specified whenever they bind.

Source: daily CSVs (no yearly history exists)
    https://docs.misoenergy.org/marketreports/{YYYYMMDD}_da_pbc.csv   (named D-1 for market day D)
    https://docs.misoenergy.org/marketreports/{YYYYMMDD}_rt_pbc.csv   (named D+1 for market day D)
Each row has an explicit MARKET_HOUR_EST timestamp, which we use rather than the file name.
Whether it marks the start or end of the hour is not documented; ``hour_label`` lets the caller choose,
and notebooks/03 picks the convention empirically (the one that fits MCC better).

Usage:
    python -m src.data.miso_pbc --start 2024-12-01 --end 2026-11-30
"""

from __future__ import annotations

import argparse
import io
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

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "pbc"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
URL = "https://docs.misoenergy.org/marketreports/{d:%Y%m%d}_{mkt}_pbc.csv"
MISO_TZ = "EST"
log = logging.getLogger(__name__)


def download(day: pd.Timestamp, mkt: str, retries: int = 4) -> Path | None:
    path = RAW_DIR / mkt / f"{day:%Y%m%d}.csv"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(URL.format(d=day, mkt=mkt), timeout=60) as r:
                data = r.read()
            path.write_bytes(data)
            return path
        except urllib.error.HTTPError as e:
            if e.code == 404:
                log.warning("missing %s %s", mkt, day.date())
                return None
            time.sleep(2**attempt)
        except Exception:
            time.sleep(2**attempt)
    raise RuntimeError(f"failed {mkt} {day.date()}")


def parse(path: Path) -> pd.DataFrame:
    """Parse one daily file; returns columns market_hour_est (naive EST), constraint_name, shadow_price, pc1."""
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith("MARKET_HOUR_EST"))
    body = [l for l in lines[hdr:] if l.strip() and not l.startswith('"MISO MAKES')]
    df = pd.read_csv(io.StringIO("\n".join(body)), index_col=False, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    if df.empty:
        return pd.DataFrame(columns=["market_hour_est", "constraint_name", "shadow_price", "pc1"])
    return pd.DataFrame({
        "market_hour_est": pd.to_datetime(df["MARKET_HOUR_EST"].str.strip(), format="mixed", dayfirst=False),  # formats vary by file
        "constraint_name": df["CONSTRAINT_NAME"].str.strip(),
        "shadow_price": pd.to_numeric(df["PRELIMINARY_SHADOW_PRICE"]),
        "pc1": pd.to_numeric(df["PC1"], errors="coerce"),
    })


def build(start: str, end: str, workers: int = 4) -> dict[str, pd.DataFrame]:
    days = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=2), pd.Timestamp(end) + pd.Timedelta(days=2))
    out = {}
    with ThreadPoolExecutor(workers) as ex:
        for mkt in ("da", "rt"):
            paths = [p for p in ex.map(lambda d: download(d, mkt), days) if p is not None]
            df = pd.concat([parse(p) for p in paths], ignore_index=True).drop_duplicates()
            out[mkt] = df.sort_values(["market_hour_est", "constraint_name"]).reset_index(drop=True)
    return out


def to_utc_hour_start(market_hour_est: pd.Series, hour_label: str) -> pd.Series:
    """hour_label='start': timestamp is the hour's start; 'end': the hour's end (hour-ending)."""
    shift = pd.Timedelta(0) if hour_label == "start" else pd.Timedelta(hours=1)
    return (market_hour_est - shift).dt.tz_localize(MISO_TZ).dt.tz_convert("UTC")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-12-01")
    ap.add_argument("--end", default="2026-11-30")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = build(args.start, args.end)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for mkt, df in res.items():
        p = PROCESSED_DIR / f"pbc_{mkt}_raw.parquet"
        df.to_parquet(p, index=False)
        log.info("Wrote %s (%d rows); constraints: %s", p.name, len(df), df.constraint_name.value_counts().to_dict())


if __name__ == "__main__":
    main()
