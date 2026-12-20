"""Node-minus-hub features (price, calendar, tail) for the 46 nodes with data in both 2017-22 and 2023-26.

Usage: PYTHONPATH=. .venv/bin/python scripts/build_node_features_long.py
Writes data/processed/features_node_spread_long.parquet and node_spread_nodes_long.csv.
"""
import time
import pandas as pd
from src.features.node_spread import load_panel_long, node_features, tail_features, check_no_lookahead, HUB
from src.data.miso_lmp_hist import PROCESSED

t0 = time.time()
P = load_panel_long()
sp = P["lmp_da"] - P["lmp_rt"]
c_old, c_new = sp.loc["2017-01-01":"2022-12-31"].notna().mean(), sp.loc["2023-01-01":].notna().mean()
frozen = PROCESSED / "node_spread_nodes_long.csv"
if frozen.exists():  # frozen 2026-12-20 (pre-registrations depend on it); never re-select once it exists
    nodes = pd.read_csv(frozen, header=None)[0].tolist()
else:
    n09 = pd.read_csv(PROCESSED / "node_spread_nodes.csv", header=None)[0].tolist()
    nodes = [n for n in n09 if c_old.get(n, 0) >= .95 and c_new.get(n, 0) >= .95]
X = node_features(P, nodes)
check_no_lookahead(X)
X = X.join(tail_features(P, nodes))
X.to_parquet(PROCESSED / "features_node_spread_long.parquet")
if not frozen.exists():
    pd.Series(nodes).to_csv(frozen, index=False, header=False)
print(f"{len(nodes)} nodes, {len(X):,} rows, {time.time() - t0:.0f} s")
