"""MISO wind forecasts (as issued) and actual wind generation.

Forecasts: MISO's daily Multiday Operating Margin report
    https://docs.misoenergy.org/marketreports/{YYYYMMDD}_mom.xlsx
  - Sheet "WIND HOURLY": hourly forecast by region (North, Central, South, MISO) for the file's
    date and the next 6 days, labelled "DAY HE" (hour ending, MISO market time = EST).
  - Published ~18:40 EST on the file date; the issue time is the workbook's 'modified'
    property (UTC; matches the web server's Last-Modified).
  - Sheet "WIND UNCERTAINTY": installed wind capacity and MISO's own error statistics by lead day.
  For operating day D, the latest issue before the DA decision time (10:00 EPT on D-1) is the
  file dated D-2. The one dated D-1 appears after the DA market clears.

Actuals:
  - MISO "Historical Generation Fuel Mix", historical_gen_fuel_mix_{YYYY}.xlsx: hourly by region and
    fuel, "DA Cleared UDS Generation" and RT generation (state estimator). Published per year after it
    ends, so 2026 is not available yet.
  - EIA-930 (EIA Hourly Electric Grid Monitor) six-month bulk files: MISO-wide hourly net
    generation from wind, used for 2026 and to cross-check MISO's numbers.

Usage:
    python -m src.data.miso_wind --start 2024-12-01 --end 2026-11-30
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:  # pragma: no cover
    pass

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data" / "raw"
PROCESSED = PROJECT_ROOT / "data" / "processed"
MISO_TZ = "EST"
MOM_URL = "https://docs.misoenergy.org/marketreports/{d:%Y%m%d}_mom.xlsx"
FUEL_URL = "https://docs.misoenergy.org/marketreports/historical_gen_fuel_mix_{y}.xlsx"
EIA_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{y}_{h}.csv"
log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")


def _download(url: str, path: Path, retries: int = 4) -> Path | None:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            tmp = path.with_suffix(path.suffix + ".tmp")
            with urllib.request.urlopen(url, timeout=120) as r:
                tmp.write_bytes(r.read())
            tmp.rename(path)
            return path
        except urllib.error.HTTPError as e:
            if e.code == 404:
                log.warning("404 %s", url)
                return None
            time.sleep(2**attempt)
        except Exception:
            time.sleep(2**attempt)
    raise RuntimeError(f"failed {url}")


# ----------------------------------------------------------------------------- MOM forecasts
def he_to_utc(date: pd.Series, hour_ending: pd.Series, shift_hours: int = 0) -> pd.Series:
    """MISO 'hour ending' label (EST) -> UTC interval start. shift_hours is for alignment tests only."""
    est = pd.to_datetime(date) + pd.to_timedelta(hour_ending.astype(int) - 1 + shift_hours, unit="h")
    return est.dt.tz_localize(MISO_TZ).dt.tz_convert("UTC")


def parse_mom(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (hourly wind forecast long table, uncertainty table) for one MOM file."""
    x = pd.ExcelFile(path, engine="openpyxl")
    issued = pd.Timestamp(x.book.properties.modified).tz_localize("UTC")
    raw = pd.read_excel(x, sheet_name="WIND HOURLY", header=None)
    hdr = raw.index[raw[0].astype(str).str.strip().str.upper().isin(["DAY HE"])][0]
    df = raw.iloc[hdr + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[hdr]]
    df = df[df["DAY HE"].astype(str).str.contains(r"\d{1,2}/\d{1,2}/\d{4}\s+\d+", regex=True, na=False)]
    lab = df["DAY HE"].astype(str).str.replace("*", "", regex=False).str.strip()
    date = pd.to_datetime(lab.str.split().str[0], format="%m/%d/%Y")
    he = lab.str.split().str[-1].astype(int)
    df["interval_start_utc"] = he_to_utc(date, he)
    regions = [c for c in ["North", "Central", "South", "MISO"] if c in df.columns]
    fc = df.melt(id_vars="interval_start_utc", value_vars=regions, var_name="region", value_name="forecast_mw")
    fc["forecast_mw"] = pd.to_numeric(fc["forecast_mw"], errors="coerce")
    fc.insert(0, "issue_time_utc", issued)
    fc.insert(1, "file_date", pd.Timestamp(re.search(r"(\d{8})_mom", path.name).group(1)))

    # Uncertainty sheet: rows = metric, columns = lead days
    try:
        u = pd.read_excel(x, sheet_name="WIND UNCERTAINTY", header=None)
        hdr_u = u.index[u.iloc[:, 1].astype(str).str.contains(r"\d+/\d+/\d+\s+HE", regex=True, na=False)][0]
        cols = u.iloc[hdr_u, 1:].astype(str).tolist()
        rows = {}
        for i in range(hdr_u + 1, len(u)):
            name = str(u.iat[i, 0]).strip()
            if name and name != "nan" and not name.startswith(("**", "MISO MAKES")):
                rows[name] = pd.to_numeric(u.iloc[i, 1:], errors="coerce").to_numpy()
        unc = pd.DataFrame(rows, index=cols).reset_index(names="peak_hour_label")
        unc.insert(0, "lead_day", range(1, len(unc) + 1))
        unc.insert(0, "issue_time_utc", issued)
        unc.insert(1, "file_date", fc["file_date"].iat[0])
    except Exception as e:  # sheet missing / format change
        log.warning("no uncertainty sheet in %s: %s", path.name, e)
        unc = pd.DataFrame()
    return fc.dropna(subset=["forecast_mw"]), unc


def build_forecasts(start: str, end: str, workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=7), end)
    with ThreadPoolExecutor(workers) as ex:
        paths = list(ex.map(lambda d: _download(MOM_URL.format(d=d), RAW / "mom" / f"{d:%Y%m%d}_mom.xlsx"), days))
    fcs, uncs = [], []
    for p in paths:
        if p is None:
            continue
        try:
            fc, unc = parse_mom(p)
            fcs.append(fc); uncs.append(unc)
        except Exception as e:
            log.warning("could not parse %s: %s", p.name, e)
    return pd.concat(fcs, ignore_index=True), pd.concat(uncs, ignore_index=True)


# ----------------------------------------------------------------------------- actuals
def parse_fuel_mix(path: Path, shift_hours: int = 0) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=0, header=None, engine="openpyxl")
    hdr = raw.index[raw.apply(lambda r: r.astype(str).str.strip().eq("Market Date").any(), axis=1)][0]
    df = raw.iloc[hdr + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[hdr]]
    df = df[df["Fuel Type"].astype(str).str.strip().str.lower() == "wind"]
    da_col = next(c for c in df.columns if c.startswith("DA Cleared"))
    rt_col = next(c for c in df.columns if "RT Generation" in c)
    out = pd.DataFrame({
        "interval_start_utc": he_to_utc(pd.to_datetime(df["Market Date"]), pd.to_numeric(df["HourEnding"]), shift_hours),
        "region": df["Region"].astype(str).str.strip(),
        "da_cleared_mw": pd.to_numeric(df[da_col], errors="coerce"),
        "rt_gen_mw": pd.to_numeric(df[rt_col], errors="coerce"),
    })
    tot = out.groupby("interval_start_utc", as_index=False)[["da_cleared_mw", "rt_gen_mw"]].sum(min_count=1)
    tot["region"] = "MISO"
    return pd.concat([out, tot], ignore_index=True).sort_values(["interval_start_utc", "region"]).reset_index(drop=True)


def parse_eia930(path: Path, ba: str = "MISO") -> pd.DataFrame:
    """MISO-wide hourly wind net generation from an EIA-930 six-month file.

    Uses EIA's cleaned '(Adjusted)' series. The schema changed in 2025: one 'Wind' column became
    'Wind without/with Integrated Battery Storage'; all wind columns are summed.
    """
    header = pd.read_csv(path, nrows=0).columns
    wind = [c for c in header if "from Wind" in c and c.endswith("(Adjusted)")]
    if not wind:
        raise ValueError(f"no adjusted wind columns in {path.name}")
    df = pd.read_csv(path, usecols=["Balancing Authority", "UTC Time at End of Hour", *wind],
                     thousands=",", low_memory=False)
    df = df[df["Balancing Authority"] == ba]
    end = pd.to_datetime(df["UTC Time at End of Hour"], format="mixed").dt.tz_localize("UTC")
    w = df[wind].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    return pd.DataFrame({"interval_start_utc": (end - pd.Timedelta(hours=1)).reset_index(drop=True), "wind_mw_eia": w.reset_index(drop=True)}) \
        .drop_duplicates("interval_start_utc").sort_values("interval_start_utc").reset_index(drop=True)


def build_actuals(start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    fm = [parse_fuel_mix(p) for y in years if (p := _download(FUEL_URL.format(y=y), RAW / "fuel_mix" / f"historical_gen_fuel_mix_{y}.xlsx"))]
    eia = []
    for y in years:
        for h in ("Jan_Jun", "Jul_Dec"):
            p = _download(EIA_URL.format(y=y, h=h), RAW / "eia930" / f"EIA930_BALANCE_{y}_{h}.csv")
            if p is not None:
                eia.append(parse_eia930(p))
    return pd.concat(fm, ignore_index=True), pd.concat(eia, ignore_index=True).drop_duplicates("interval_start_utc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-12-01")
    ap.add_argument("--end", default="2026-11-30")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fc, unc = build_forecasts(args.start, args.end)
    fm, eia = build_actuals(args.start, args.end)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, df in [("wind_forecast_mom", fc), ("wind_uncertainty_mom", unc), ("wind_actual_miso", fm), ("wind_actual_eia", eia)]:
        df.to_parquet(PROCESSED / f"{name}.parquet", index=False)
        log.info("Wrote %s: %d rows", name, len(df))


if __name__ == "__main__":
    main()
