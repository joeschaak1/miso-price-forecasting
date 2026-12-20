"""Rebuild MISO wind forecasts (MOM reports) and actuals for 2023-01 .. 2026-11 into data/processed/*_long.parquet.

Used by notebooks 08-11 (wind_panel("_long")). The original 2024-12+ files stay untouched for notebooks 04-06.
Usage: PYTHONPATH=. .venv/bin/python scripts/build_wind_long.py
"""
import logging
from src.data.miso_wind import build_forecasts, build_actuals, PROCESSED
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
fc, unc = build_forecasts("2023-01-01", "2026-11-30")
fm, eia = build_actuals("2023-01-01", "2026-11-30")
for name, df in [("wind_forecast_mom", fc), ("wind_uncertainty_mom", unc), ("wind_actual_miso", fm), ("wind_actual_eia", eia)]:
    df.to_parquet(PROCESSED / f"{name}_long.parquet", index=False)
    logging.info("Wrote %s_long: %d rows", name, len(df))
