"""Build wide hourly panels (hours x nodes) of LMP components from the daily LMP cache.

    python -m src.data.node_panel --prefixes NSP OTP MP GRE SMP MDU ALTW MEC MPW

writes data/processed/node_panel_{da,rt}_{component}.parquet with a UTC hourly index
and one column per node, for every node whose name starts with one of the prefixes
(plus the eight MISO trading hubs).
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.data.miso_lmp import PROCESSED_DIR, _cache_path

UPPER_MIDWEST_PREFIXES = ["NSP", "OTP", "MP", "GRE", "SMP", "MDU", "ALTW", "MEC", "MPW"]
HUBS = ["MINN.HUB", "ILLINOIS.HUB", "INDIANA.HUB", "MICHIGAN.HUB", "ARKANSAS.HUB", "LOUISIANA.HUB", "MS.HUB", "TEXAS.HUB"]
log = logging.getLogger(__name__)


def _keep(name: str, prefixes) -> bool:
    return name in HUBS or name.split(".")[0] in prefixes


def build(market: str, start: str, end: str, prefixes, components=("congestion", "lmp")) -> dict[str, pd.DataFrame]:
    frames = []
    for d in pd.date_range(start, end, freq="D"):
        t = pq.read_table(_cache_path(market, d), columns=["interval_start_utc", "location", *components])
        locs = pc.unique(t["location"]).to_pylist()
        keep = [l for l in locs if _keep(l, prefixes)]
        frames.append(t.filter(pc.is_in(t["location"], value_set=pa_array(keep))).to_pandas())
    long = pd.concat(frames, ignore_index=True)
    out = {}
    for c in components:
        w = long.pivot(index="interval_start_utc", columns="location", values=c).astype("float32")
        out[c] = w.sort_index()
    return out


def pa_array(values):
    import pyarrow as pa
    return pa.array(values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-12-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--prefixes", nargs="+", default=UPPER_MIDWEST_PREFIXES)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for m in ("da", "rt"):
        for comp, w in build(m, args.start, args.end, args.prefixes).items():
            p = PROCESSED_DIR / f"node_panel_{m}_{comp}.parquet"
            w.to_parquet(p)
            log.info("Wrote %s: %d hours x %d nodes, %.2f%% missing", p.name, *w.shape, 100 * w.isna().mean().mean())


if __name__ == "__main__":
    main()
