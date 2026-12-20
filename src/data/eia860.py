"""MISO wind fleet from EIA-860 (2025 release): location, capacity, hub height, online date, region, LMP node.

Source: https://www.eia.gov/electricity/data/eia860/ (annual zip, cached in data/raw/eia860/).
- 3_2_Wind: generator-level capacity, online date, turbine count and model, hub height (ft).
- 2___Plant: latitude/longitude, balancing authority.
- 3_1_Generator: 'RTO/ISO LMP Node Designation' (the MISO CPNode the unit settles at, when reported).

Region: MISO's North/Central/South reporting regions are mapped by state. North = MN, ND, SD, MT, WI, IA
(local resource zones 1-3), Central = IL, MO, IN, KY, MI, South = AR, LA, MS, TX. The Michigan Upper
Peninsula is technically North; that is a small error.

Usage: python -m src.data.eia860
"""

from __future__ import annotations

import io
import urllib.request
import warnings
import zipfile

import pandas as pd

from src.data.miso_wind import PROCESSED, RAW

YEAR = 2025
URL = "https://www.eia.gov/electricity/data/eia860/xls/eia860{y}.zip"
REGION = {**{s: "North" for s in ["MN", "ND", "SD", "MT", "WI", "IA"]},
          **{s: "Central" for s in ["IL", "MO", "IN", "KY", "MI"]},
          **{s: "South" for s in ["AR", "LA", "MS", "TX"]}}
warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")


def _dir(year: int = YEAR):
    d = RAW / "eia860" / str(year)
    if not (d / f"3_2_Wind_Y{year}.xlsx").exists():
        d.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL.format(y=year), timeout=300) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(d)
    return d


def wind_fleet(year: int = YEAR, ba: str = "MISO") -> pd.DataFrame:
    d = _dir(year)
    w = pd.read_excel(d / f"3_2_Wind_Y{year}.xlsx", sheet_name="Operable", header=1)
    p = pd.read_excel(d / f"2___Plant_Y{year}.xlsx", header=1)
    g = pd.read_excel(d / f"3_1_Generator_Y{year}.xlsx", sheet_name="Operable", header=1,
                      usecols=["Plant Code", "Generator ID", "RTO/ISO LMP Node Designation"])
    w = w.merge(p[["Plant Code", "Latitude", "Longitude", "Balancing Authority Code"]], on="Plant Code", how="left")
    w = w.merge(g, on=["Plant Code", "Generator ID"], how="left")
    w = w[w["Balancing Authority Code"] == ba].copy()
    hub_ft = pd.to_numeric(w["Turbine Hub Height (Feet)"], errors="coerce")
    out = pd.DataFrame({
        "plant_code": w["Plant Code"].astype(int), "generator_id": w["Generator ID"].astype(str),
        "plant_name": w["Plant Name"], "state": w["State"],
        "lat": pd.to_numeric(w["Latitude"], errors="coerce"), "lon": pd.to_numeric(w["Longitude"], errors="coerce"),
        "capacity_mw": pd.to_numeric(w["Nameplate Capacity (MW)"], errors="coerce"),
        "online": pd.to_datetime(dict(year=w["Operating Year"], month=w["Operating Month"], day=1), errors="coerce"),
        "n_turbines": pd.to_numeric(w["Number of Turbines"], errors="coerce"),
        "turbine_model": w["Predominant Turbine Model Number"].astype(str),
        "manufacturer": w["Predominant Turbine Manufacturer"].astype(str),
        "hub_height_m": hub_ft * 0.3048,
        "design_wind_speed_ms": pd.to_numeric(w["Design Wind Speed (mph)"], errors="coerce") * 0.44704,
        "lmp_node": w["RTO/ISO LMP Node Designation"],
    })
    out["region"] = out["state"].map(REGION)
    return out.dropna(subset=["lat", "lon", "capacity_mw"]).reset_index(drop=True)


def main():
    f = wind_fleet()
    f.to_parquet(PROCESSED / "miso_wind_fleet.parquet", index=False)
    print(f"{len(f)} MISO wind generators, {f.capacity_mw.sum():,.0f} MW")
    print(f.groupby("region", dropna=False).capacity_mw.agg(["count", "sum"]).round(0))


if __name__ == "__main__":
    main()
