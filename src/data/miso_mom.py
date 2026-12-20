"""Daily peak-hour operating margin from MISO's Multiday Operating Margin (MOM) reports.

Each `YYYYMMDD_mom.xlsx` (cached in data/raw/mom by src/data/miso_wind.py) has sheets MISO, NORTH, CENTRAL,
NORTH+CENTRAL and SOUTH. Their columns are the next 7 days, each at that day's forecast peak hour
("12/2/26 HE 09"), and their rows are capacity and load quantities: resource committed and uncommitted
(by lead time), wind and solar forecast, projected load, reserve requirement, and resource operating
margin. The first column is the day after the file date.

Output: data/processed/mom_margin.parquet, long by (file_date, issue_time_utc, region, market_date)
with one column per metric (snake_case).

Usage: python -m src.data.miso_mom
"""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path

import pandas as pd

from src.data.miso_wind import PROCESSED, RAW

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
SHEETS = {"MISO": "MISO", "NORTH": "North", "CENTRAL": "Central", "SOUTH": "South"}
KEEP = {  # label in the sheet (first occurrence) -> column name
    "RESOURCE COMMITTED": "committed_mw",
    "RESOURCE UNCOMMITTED": "uncommitted_mw",
    "Uncommitted < 4 hr": "uncommitted_lt4h_mw",
    "Wind Forecast": "wind_fc_peak_mw",
    "Solar Forecast": "solar_fc_peak_mw",
    "MISO resources available": "resources_mw",
    "NSI (+ export, - import)": "nsi_mw",
    "Projected Load": "load_fc_peak_mw",
    "Operating Reserve Requirement": "reserve_req_mw",
    "Resource Operating Margin *": "margin_mw",
}
_HDR = re.compile(r"(\d{1,2}/\d{1,2}/\d{2,4})\s+HE\s*(\d+)")


def parse_margin(path: Path) -> pd.DataFrame:
    x = pd.ExcelFile(path, engine="openpyxl")
    issued = pd.Timestamp(x.book.properties.modified).tz_localize("UTC")
    file_date = pd.Timestamp(re.search(r"(\d{8})_mom", path.name).group(1))
    out = []
    for sheet, region in SHEETS.items():
        if sheet not in x.sheet_names:
            continue
        df = pd.read_excel(x, sheet_name=sheet, header=None)
        hdr_row = next(i for i in range(len(df)) if _HDR.search(str(df.iat[i, 1])))
        heads = [_HDR.search(str(v)) for v in df.iloc[hdr_row, 1:]]
        cols = [(j + 1, pd.to_datetime(m.group(1), format="mixed"), int(m.group(2))) for j, m in enumerate(heads) if m]
        labels = df.iloc[:, 0].astype(str).str.strip()
        rec = {(d, he): {"market_date": d, "peak_he": he} for _, d, he in cols}
        for lab, name in KEEP.items():
            hit = labels[labels == lab.strip()]
            if hit.empty:
                continue
            i = hit.index[0]
            for j, d, he in cols:
                rec[(d, he)][name] = pd.to_numeric(df.iat[i, j], errors="coerce")
        part = pd.DataFrame(list(rec.values()))
        part.insert(0, "region", region)
        out.append(part)
    res = pd.concat(out, ignore_index=True)
    res.insert(0, "issue_time_utc", issued)
    res.insert(0, "file_date", file_date)
    return res


def build() -> pd.DataFrame:
    frames = []
    for p in sorted((RAW / "mom").glob("*_mom.xlsx")):
        try:
            frames.append(parse_margin(p))
        except Exception as e:  # format drift: log, skip
            log.warning("skip %s: %s", p.name, e)
    df = pd.concat(frames, ignore_index=True)
    df["lead_day"] = (df["market_date"] - df["file_date"]).dt.days
    return df


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = build()
    df.to_parquet(PROCESSED / "mom_margin.parquet", index=False)
    log.info("Wrote mom_margin: %d rows, %d files", len(df), df.file_date.nunique())


if __name__ == "__main__":
    main()
