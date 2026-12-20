"""Download, parse and cache MISO binding constraints (DA hourly, RT 5-minute).

Source: MISO yearly historical reports (updated daily for the current year)
    https://docs.misoenergy.org/marketreports/{YYYY}_da_bc_HIST.csv
    https://docs.misoenergy.org/marketreports/{YYYY}_rt_bc_HIST.csv

We parse the raw CSVs ourselves instead of using gridstatus's yearly readers because,
in gridstatus 0.37.0, the RT reader (a) treats 5-minute intervals as hourly and
(b) places the day's last interval, labelled "00:00" (= 24:00, interval ending at
midnight), at the *start* of the market date, a 24 h error. Both are covered in tests.

Conventions in the raw files (verified against the data):
- DA "Hour of Occurrence" = hour ending 01..24, market date in EST.
- RT "Hour of Occurrence" = 5-minute interval *ending* HH:MM; "00:00" is the last
  interval of the market date (ends at midnight of the next calendar day).
- Shadow prices use accounting format: "($41.94)" = -41.94. RT is always <= 0.
  About 7% of DA rows are > 0 (mostly base-case constraints in MISO North). Sign is kept as published.
- Each constraint has a transmission demand curve (BP/PC): a shadow price at the
  curve's penalty price means the limit was *violated*, not just reached.

Outputs (data/processed/):
    constraints_da_hourly.parquet   one row per binding (hour, constraint)
    constraints_rt_5min.parquet     one row per binding (5-min interval, constraint)
    constraints_rt_hourly.parquet   hourly mean of 5-min shadow prices, zeros
                                     included for non-binding intervals (matches how
                                     the RT hourly LMP averages the 5-min LMPs)
    constraint_dim.parquet          constraint_id -> name, branch, contingency, CAs, region

Usage:
    python -m src.data.miso_constraints --start 2024-12-01 --end 2026-11-30
"""

from __future__ import annotations

import argparse
import logging
import os
import urllib.request
import zlib
from pathlib import Path

try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:  # pragma: no cover
    pass

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "constraints"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
URL = "https://docs.misoenergy.org/marketreports/{year}_{mkt}_bc_HIST.csv"
MISO_TZ = "EST"
BRANCH_COL = "Branch Name ( Branch Type / From CA / To CA )"

# Control areas (from/to CA codes in branch names) covering MN / ND / SD / IA.
# NSP (Xcel), OTP (Otter Tail), MP (Minnesota Power), GRE (Great River), SMP (SMMPA),
# MDU (Montana-Dakota), ALTW (Alliant West, IA/MN), MEC (MidAmerican), MPW (Muscatine),
# WAUE (WAPA Upper Great Plains East, ND/SD seam).
UPPER_MIDWEST_CAS = {"NSP", "OTP", "MP", "GRE", "SMP", "MDU", "ALTW", "MEC", "MPW", "WAUE"}

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- download
def raw_path(year: int, mkt: str) -> Path:
    return RAW_DIR / f"{year}_{mkt}_bc_HIST.csv"


def download(year: int, mkt: str, refresh: bool = False) -> Path:
    """Cache one yearly file. The current year's file grows daily: pass refresh=True to update it."""
    path = raw_path(year, mkt)
    if path.exists() and not refresh:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    log.info("Downloading %s", URL.format(year=year, mkt=mkt))
    urllib.request.urlretrieve(URL.format(year=year, mkt=mkt), tmp)
    tmp.rename(path)
    return path


# ----------------------------------------------------------------------------- parsing
def parse_money(s: pd.Series) -> pd.Series:
    """'($1,234.50)' -> -1234.5 ; '$12.00' -> 12.0"""
    s = s.astype(str).str.strip().str.replace(r"[\$,\s]", "", regex=True)
    s = s.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(s, errors="raise")


def _read_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=2, dtype=str)
    # Trailer lines (report version, disclaimer) have no parseable market date.
    df = df[df["Market Date"].str.match(r"^\d{1,2}/\d{1,2}/\d{4}$", na=False)].copy()
    df["market_date"] = pd.to_datetime(df["Market Date"], format="%m/%d/%Y")
    return df


def da_interval_start(market_date: pd.Series, hour_ending: pd.Series) -> pd.Series:
    he = pd.to_numeric(hour_ending.str.strip()).astype(int)
    if not he.between(1, 24).all():
        raise ValueError("DA hour ending outside 1..24")
    est = (market_date + pd.to_timedelta(he - 1, unit="h")).dt.tz_localize(MISO_TZ)
    return est.dt.tz_convert("UTC")


def rt_interval_start(market_date: pd.Series, interval_ending: pd.Series) -> pd.Series:
    t = pd.to_timedelta(interval_ending.str.strip() + ":00")
    t = t.where(t != pd.Timedelta(0), pd.Timedelta(hours=24))  # "00:00" = 24:00
    if not ((t % pd.Timedelta(minutes=5)) == pd.Timedelta(0)).all():
        raise ValueError("RT interval not on 5-minute grid")
    est = (market_date + t - pd.Timedelta(minutes=5)).dt.tz_localize(MISO_TZ)
    return est.dt.tz_convert("UTC")


def parse_branch(branch: pd.Series) -> pd.DataFrame:
    """'XRDS XRDSGRANC11_1 1 (LN/NSP/NSP)' -> type LN, from_ca NSP, to_ca NSP."""
    x = branch.str.extract(r"\((?P<branch_type>\w+)/(?P<from_ca>[^/]+)/(?P<to_ca>[^)]+)\)\s*$")
    return x


MAX_VALID_ID = 2_000_000  # published IDs are < ~600k; HIST files contain rare ~5e9 / 0 IDs


def _constraint_key(branch: pd.Series, contingency: pd.Series) -> pd.Series:
    return branch.fillna("").str.strip() + "|" + contingency.fillna("").str.strip()


def canonical_ids(raw_id: pd.Series, branch: pd.Series, contingency: pd.Series) -> pd.Series:
    """Clean constraint IDs.

    MISO's yearly files occasionally publish a blank ID, an ID of 0, or a ~5e9 ID for a
    constraint that elsewhere (e.g. the daily report) has its normal ID. For those rows:
    1. use the most common valid ID seen with the same branch + contingency, else
    2. a stable negative surrogate (CRC32 of branch|contingency), which never collides with
       MISO's positive IDs.
    """
    ids = pd.to_numeric(raw_id, errors="coerce").copy()  # to_numeric may return its input
    bad = ids.isna() | (ids <= 0) | (ids > MAX_VALID_ID)
    key = _constraint_key(branch, contingency)
    lookup = (pd.DataFrame({"key": key[~bad], "id": ids[~bad]})
              .groupby("key")["id"].agg(lambda s: s.mode().iat[0]))
    fixed = key[bad].map(lookup)
    surrogate = key[bad].map(lambda k: -(zlib.crc32(k.encode()) + 1))
    ids.loc[bad] = fixed.fillna(surrogate)
    return ids.astype("int64")


def parse_file(path: Path, mkt: str) -> pd.DataFrame:
    df = _read_raw(path)
    n0 = len(df)
    df = df.drop_duplicates()
    if len(df) < n0:
        log.info("%s: dropped %d exact duplicate rows", path.name, n0 - len(df))
    if mkt == "da":
        start = da_interval_start(df["market_date"], df["Hour of Occurrence"])
        sp = parse_money(df["Shadow Price"])
        nerc = df.get("Flowgate NERC ID", pd.Series(pd.NA, index=df.index))
    else:
        start = rt_interval_start(df["market_date"], df["Hour of Occurrence"])
        sp = parse_money(df["Preliminary Shadow Price"])
        nerc = df["Flowgate NERCID"]
    pc1 = pd.to_numeric(df["PC1"], errors="coerce")
    pc2 = pd.to_numeric(df["PC2"], errors="coerce")
    out = pd.DataFrame(
        {
            "interval_start_utc": start,
            "market_date": df["market_date"].dt.date,
            "raw_constraint_id": pd.to_numeric(df["Constraint_ID"], errors="coerce"),
            "constraint_name": df["Constraint Name"],
            "branch_name": df[BRANCH_COL],
            "contingency": df["Contingency Description"].str.strip(),
            "flowgate_nerc_id": nerc,
            "shadow_price": sp,
            "override": pd.to_numeric(df["Override"], errors="coerce").fillna(0).astype(int),
            "pc1": pc1,
            "pc2": pc2,
            "description": df["Constraint Description"],
        }
    )
    # At or beyond the first penalty step of the demand curve: limit violated / relaxed.
    out["at_penalty"] = pc1.notna() & (out["shadow_price"].abs() >= pc1 - 0.01)
    return out.reset_index(drop=True)


def collapse_repeats(df: pd.DataFrame) -> pd.DataFrame:
    """Sum shadow prices when one constraint_id appears more than once in an interval.

    Rare (<0.02% of total |shadow price|): looks like parallel elements published under
    one ID. Summing is exact for MCC if they share a shift factor. n_rows records it.
    """
    keys = ["interval_start_utc", "constraint_id"]
    df = df.sort_values(keys)
    agg = {c: "first" for c in df.columns if c not in keys}
    agg.update(shadow_price="sum", at_penalty="max", override="max")
    out = df.groupby(keys, sort=False).agg(agg)
    out["n_rows"] = df.groupby(keys, sort=False).size()
    return out.reset_index()


def build_dim(*frames: pd.DataFrame) -> pd.DataFrame:
    """One row per constraint_id with the most frequent label fields."""
    df = pd.concat([f[["constraint_id", "constraint_name", "branch_name", "contingency"]] for f in frames])
    mode = lambda s: s.mode().iat[0] if s.notna().any() else pd.NA
    dim = df.groupby("constraint_id").agg(
        constraint_name=("constraint_name", mode),
        branch_name=("branch_name", mode),
        contingency=("contingency", mode),
        n_names=("constraint_name", "nunique"),
        n_contingencies=("contingency", "nunique"),
    )
    dim = dim.join(parse_branch(dim["branch_name"].astype(str)))
    dim["upper_midwest"] = dim["from_ca"].isin(UPPER_MIDWEST_CAS) | dim["to_ca"].isin(UPPER_MIDWEST_CAS)
    return dim.reset_index()


def rt_to_hourly(rt5: pd.DataFrame) -> pd.DataFrame:
    """Hourly RT shadow price = mean over the 12 five-minute intervals (non-binding = 0).

    The RT hourly LMP (and its MCC) is the average of the 5-minute values, and
    MCC_5min = -sum_k SF_k * mu_k,5min, so the hourly regressor for constraint k is
    sum(mu over binding intervals) / 12.
    """
    hour = rt5["interval_start_utc"].dt.floor("h")
    g = rt5.assign(interval_start_utc=hour).groupby(["interval_start_utc", "constraint_id"])
    out = g.agg(
        shadow_price_sum=("shadow_price", "sum"),
        n_intervals=("shadow_price", "size"),
        min_shadow_price=("shadow_price", "min"),
        n_at_penalty=("at_penalty", "sum"),
    ).reset_index()
    if (out["n_intervals"] > 12).any():
        raise ValueError("More than 12 five-minute intervals in an hour for one constraint")
    out["shadow_price"] = out["shadow_price_sum"] / 12.0
    return out.drop(columns="shadow_price_sum")


def build(start: str, end: str, refresh_current: bool = False) -> dict[str, pd.DataFrame]:
    t0 = pd.Timestamp(start, tz=MISO_TZ).tz_convert("UTC")
    t1 = (pd.Timestamp(end, tz=MISO_TZ) + pd.Timedelta(days=1)).tz_convert("UTC")  # end inclusive
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    this_year = pd.Timestamp.now(tz=MISO_TZ).year
    res = {}
    for mkt in ("da", "rt"):
        frames = []
        for y in years:
            p = download(y, mkt, refresh=refresh_current and y == this_year)
            frames.append(parse_file(p, mkt))
        df = pd.concat(frames, ignore_index=True)
        df.insert(2, "constraint_id", canonical_ids(df["raw_constraint_id"], df["branch_name"], df["contingency"]))
        df = df[(df["interval_start_utc"] >= t0) & (df["interval_start_utc"] < t1)]
        res[mkt] = collapse_repeats(df)
    res["rt_hourly"] = rt_to_hourly(res["rt"])
    res["dim"] = build_dim(res["da"], res["rt"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-12-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--refresh-current", action="store_true", help="re-download the current year's file")
    ap.add_argument("--suffix", default="", help='e.g. "_long" to write constraints_*_long.parquet without touching the main files')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = build(args.start, args.end, args.refresh_current)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    names = {"da": "constraints_da_hourly", "rt": "constraints_rt_5min",
             "rt_hourly": "constraints_rt_hourly", "dim": "constraint_dim"}
    for k, name in names.items():
        p = PROCESSED_DIR / f"{name}{args.suffix}.parquet"
        res[k].to_parquet(p, index=False)
        log.info("Wrote %s (%d rows)", p.name, len(res[k]))


if __name__ == "__main__":
    main()
