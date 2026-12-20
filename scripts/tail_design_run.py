"""Design comparison on 2023-2026 only (training from 2023-01): which node-minus-hub model to carry to the 2019-22 test.

Usage: PYTHONPATH=. .venv/bin/python scripts/tail_design_run.py
"""
import warnings; warnings.filterwarnings("ignore")
import time
import numpy as np, pandas as pd
import src.models.congestion_spread as cs
from src.features.node_spread import PRICE_FEATURES, CAL_FEATURES, TAIL_FEATURES
from src.backtest.rules import PAIR_COSTS_NETTED, COSTS
from src.data.miso_lmp_hist import PROCESSED
X = pd.read_parquet(PROCESSED / "features_node_spread_long.parquet")
X = X[X.index.get_level_values(0) >= pd.Timestamp("2023-01-01", tz="EST")]
base = PRICE_FEATURES + CAL_FEATURES
preds = {}
for name, fn in [
    ("A sq-error price+cal (nb09 w/o wind)", lambda: cs.walk_forward(X, base, "2023-07", "2026-11", loss="squared_error")),
    ("B sq-error + tail features", lambda: cs.walk_forward(X, base + TAIL_FEATURES, "2023-07", "2026-11", loss="squared_error")),
    ("C tail classifier, |r|>20", lambda: cs.walk_forward_tail(X, base + TAIL_FEATURES, "2023-07", "2026-11", big=20).score),
    ("D tail classifier, |r|>50", lambda: cs.walk_forward_tail(X, base + TAIL_FEATURES, "2023-07", "2026-11", big=50).score),
]:
    t0 = time.time(); preds[name] = fn().rename("pred"); print(f"{name}: {time.time() - t0:.0f}s", flush=True)
Pd = pd.concat(preds, axis=1); Pd.to_parquet(PROCESSED / "tail_design_preds.parquet")
y = X.target
for k in Pd.columns:
    p = Pd[k].dropna(); yy = y.reindex(p.index)
    line = f"{k:38s} Spearman {p.rank().corr(yy.rank()):+.3f} |"
    for pct in (0.8, 0.9):
        pos = cs.pair_positions(p, pct)
        df = cs.pair_pnl(pos, yy, PAIR_COSTS_NETTED["base"]); df = df[df.pos != 0]
        g = cs.day_bootstrap(df, "gross"); n = cs.day_bootstrap(df, "net")
        dec = df[df.pos < 0]; inc = df[df.pos > 0]
        line += (f" top{1-pct:.0%}: gross ${g['per_mwh']:+.2f} [{g['ci95'][0]:+.2f},{g['ci95'][1]:+.2f}] P<=0 {g['p_le_0']:.3f} net(netted) ${n['per_mwh']:+.2f}"
                 f" excl10 ${g['excl_best10']:+,.0f} dec/inc ${dec.gross.sum()/max(len(dec),1):+.2f}/${inc.gross.sum()/max(len(inc),1):+.2f} |")
    print(line, flush=True)
