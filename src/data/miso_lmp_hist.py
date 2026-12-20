"""Long-history MISO hourly LMPs (Mar 2015 onward) for a chosen node set, from MISO's archive files.

Sources (docs.misoenergy.org/marketreports; found by probing, not documented by gridstatus):
- Monthly archives, Mar 2015 - Dec 2022: `YYYYMM_da_expost_lmp_csv.zip` and `YYYYMM_rt_lmp_final_csv.zip`, each holding
  one CSV per day (`YYYYMMDD_da_expost_lmp.csv` / `YYYYMMDD_rt_lmp_final.csv`).
- Daily files, 2023 onward: the same CSVs, unzipped.
  (Before Mar 2015, DA is in `YYYYMM_da_lmp_csv.zip`: the pre-ELMP regime, not used here.)

CSV layout: 4 header lines, then `Node,Type,Value,HE 1..HE 24`, where Value is LMP / MCC / MLC and hours ending are **EST**
("All Hours-Ending are Eastern Standard Time"). Energy = LMP - MCC - MLC.

Kept: the study nodes in src/models/sf_nodes.json plus every trading hub (name ending ".HUB"; the Type column labels
many aggregates "Hub" in older files). Output is cached per month as
data/raw/lmp_hist/{da,rt}/YYYYMM.parquet in the project schema (interval_start_utc, location, location_type, lmp,
energy, congestion, loss). Only the kept nodes are stored (about 1 MB/month), and the raw zips are not kept.

Usage: python -m src.data.miso_lmp_hist --start 2015-03 --end 2024-11
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:  # pragma: no cover
    pass

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "lmp_hist"
RAW_PANEL = ROOT / "data" / "raw" / "lmp_hist_panel"
PROCESSED = ROOT / "data" / "processed"
BASE = "https://docs.misoenergy.org/marketreports"
NAMES = {"da": "da_expost_lmp", "rt": "rt_lmp_final"}
ARCHIVE_END = pd.Period("2022-12", "M")
log = logging.getLogger(__name__)


def study_nodes() -> set[str]:
    meta = json.loads((ROOT / "src/models/sf_nodes.json").read_text())
    return set(meta["upper_midwest"]) | set(meta["contrast"])


def _get(url: str, retries: int = 5) -> bytes | None:
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 ** k)
        except Exception:
            time.sleep(2 ** k)
    raise RuntimeError(f"failed {url}")


def parse_csv(text: str, day: pd.Timestamp, keep: set[str]) -> pd.DataFrame:
    """One daily LMP CSV -> long frame for kept nodes (plus all hubs)."""
    lines = text.splitlines()
    hdr = next(i for i, ln in enumerate(lines) if ln.startswith("Node,Type,Value"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df["Node"] = df["Node"].astype(str).str.strip()
    df["Type"] = df["Type"].astype(str).str.strip()
    df = df[df["Node"].isin(keep) | df["Node"].str.endswith(".HUB")]
    he = [c for c in df.columns if c.startswith("HE ")]
    long = df.melt(id_vars=["Node", "Type", "Value"], value_vars=he, var_name="he", value_name="v")
    long["v"] = pd.to_numeric(long["v"], errors="coerce")
    w = long.pivot_table(index=["Node", "Type", "he"], columns="Value", values="v", aggfunc="first").reset_index()
    hour = w["he"].str.replace("HE ", "").astype(int)
    start = (pd.Timestamp(day) + pd.to_timedelta(hour - 1, unit="h")).dt.tz_localize("EST").dt.tz_convert("UTC")
    out = pd.DataFrame({"interval_start_utc": start, "location": w["Node"], "location_type": w["Type"],
                        "lmp": w["LMP"], "congestion": w.get("MCC"), "loss": w.get("MLC")})
    out["energy"] = out["lmp"] - out["congestion"] - out["loss"]
    return out[["interval_start_utc", "location", "location_type", "lmp", "energy", "congestion", "loss"]]


def fetch_month(market: str, month: pd.Period, keep: set[str], raw: Path = RAW) -> Path | None:
    path = raw / market / f"{month.strftime('%Y%m')}.parquet"
    if path.exists():
        return path
    name = NAMES[market]
    frames = []
    if month <= ARCHIVE_END:
        blob = _get(f"{BASE}/{month.strftime('%Y%m')}_{name}_csv.zip")
        if blob is None or len(blob) < 1000:
            log.warning("no archive for %s %s", market, month)
            return None
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for member in sorted(z.namelist()):
                day = pd.Timestamp(member[:8])
                frames.append(parse_csv(z.read(member).decode("utf-8", "replace"), day, keep))
    else:
        for day in pd.date_range(month.start_time, month.end_time.normalize()):
            blob = _get(f"{BASE}/{day:%Y%m%d}_{name}.csv")
            if blob is None:
                log.warning("missing %s %s", market, day.date())
                continue
            frames.append(parse_csv(blob.decode("utf-8", "replace"), day, keep))
    df = pd.concat(frames, ignore_index=True).sort_values(["interval_start_utc", "location"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load(market: str, locations: list[str] | None = None, raw: Path = RAW) -> pd.DataFrame:
    files = sorted((raw / market).glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df[df.location.isin(locations)] if locations else df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-03")
    ap.add_argument("--end", default="2024-11")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--panel", action="store_true",
                    help="keep all nodes of the current node panel (data/processed/node_panel_rt_lmp.parquet) -> data/raw/lmp_hist_panel")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    keep, raw = study_nodes(), RAW
    if args.panel:
        keep, raw = set(pd.read_parquet(PROCESSED / "node_panel_rt_lmp.parquet").columns), RAW_PANEL
    months = pd.period_range(args.start, args.end, freq="M")
    jobs = [(m, mo) for mo in months for m in ("da", "rt")]

    def run(job):
        m, mo = job
        t = time.time()
        p = fetch_month(m, mo, keep, raw)
        log.info("%s %s -> %s (%.0f s)", m, mo, p.name if p else None, time.time() - t)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(run, jobs))


if __name__ == "__main__":
    main()


def build_hub_spread_long(location: str = "MINN.HUB", switch: str = "2024-12-01") -> pd.DataFrame:
    """Hourly DA/RT/spread for `location`: archive history before `switch` (EST date), then the existing cache.

    Same schema as data/processed/minn_hub_da_rt_hourly.parquet. Both sources are the same MISO files (DA ex-post,
    RT final), so values should match exactly where they overlap; `overlap_check` verifies this.
    """
    cut = pd.Timestamp(switch).tz_localize("EST").tz_convert("UTC")
    parts = {}
    for m in ("da", "rt"):
        h = load(m, [location])
        h = h[h.interval_start_utc < cut].set_index("interval_start_utc")[["lmp", "energy", "congestion", "loss"]]
        parts[m] = h.add_suffix(f"_{m}")
    hist = parts["da"].join(parts["rt"], how="inner")
    cur = pd.read_parquet(PROCESSED / "minn_hub_da_rt_hourly.parquet").set_index("interval_start_utc")
    cur = cur[cur.index >= cut][hist.columns]
    out = pd.concat([hist, cur]).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    for c in ("", "energy_", "congestion_", "loss_"):
        a = "lmp" if c == "" else c.rstrip("_")
        out[f"{c}spread"] = out[f"{a}_da"] - out[f"{a}_rt"]
    out.insert(0, "location", location)
    return out


def overlap_check(location: str = "MINN.HUB", month: str = "2024-12") -> float:
    """Max |difference| between archive-path and cached LMPs over a month both cover."""
    cur = pd.read_parquet(PROCESSED / "minn_hub_da_rt_hourly.parquet").set_index("interval_start_utc")
    diffs = []
    for m in ("da", "rt"):
        h = pd.read_parquet(RAW / m / f"{pd.Period(month).strftime('%Y%m')}.parquet")
        h = h[h.location == location].set_index("interval_start_utc")["lmp"]
        j = pd.concat([h, cur[f"lmp_{m}"]], axis=1, join="inner").dropna()
        diffs.append((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
        log.info("%s overlap %s: %d hours, max |diff| %.4f", m, month, len(j), diffs[-1])
    return max(diffs)
