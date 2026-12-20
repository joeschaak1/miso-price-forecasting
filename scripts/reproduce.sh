#!/usr/bin/env bash
# Rebuild the project from raw public data, in dependency order.
#
#   scripts/reproduce.sh data        # downloads + processing (hours; about 35 GB transferred, about 2 GB stored; cached, safe to re-run)
#   scripts/reproduce.sh derive      # model runs behind notebooks 08-11 (about 2 h on a laptop)
#   scripts/reproduce.sh notebooks   # execute notebooks 01-11 in place
#   scripts/reproduce.sh all         # all of the above
#
# Every download is cached under data/raw/ and skipped if present. Model runs are deterministic (fixed seeds), so re-running
# the pre-registered scripts reproduces the registered numbers exactly. They do not re-select nodes: the frozen lists in
# data/processed/{node_spread_nodes,node_spread_nodes_long,iowa_nodes}.csv are reused when present. On a fresh clone those lists
# are re-derived by the same seeded rules from 2023-26 data coverage.
#
# Requires: Python 3.11+ venv at .venv with requirements.txt installed (see README "Setup").
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
export PYTHONPATH=.
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

data() {
  step "LMPs: all nodes, DA ex-post + RT final, Dec 2024 - Nov 2026 (+ MINN.HUB series)"
  $PY -m src.data.miso_lmp --start 2024-12-01 --end 2026-11-30
  step "Node panels (Upper Midwest + hubs)"
  $PY -m src.data.node_panel --start 2024-12-01 --end 2026-11-30
  step "Binding constraints: Dec 2024 - Nov 2026, and Jan 2023 - Nov 2026 (_long)"
  $PY -m src.data.miso_constraints --start 2024-12-01 --end 2026-11-30
  $PY -m src.data.miso_constraints --start 2023-01-01 --end 2026-11-30 --suffix _long
  step "Sub-regional power balance constraints (RDT)"
  $PY -m src.data.miso_pbc --start 2024-12-01 --end 2026-11-30
  step "Wind: MISO MOM forecasts, fuel mix, EIA-930 (2024-12+), then the 2023+ _long rebuild"
  $PY -m src.data.miso_wind --start 2024-12-01 --end 2026-11-30
  $PY scripts/build_wind_long.py
  step "Operating margin (from the MOM reports)"
  $PY -m src.data.miso_mom
  step "EIA-860 wind fleet"
  $PY -m src.data.eia860
  step "HRRR 06z D-1 80 m wind at farm points, Jan 2023 - Nov 2026 (about 25-30 GB transferred, 80 MB stored; ~1.5 h)"
  $PY -m src.data.hrrr --days 2023-01-01:2026-11-30
  step "Long LMP history: hubs + study nodes Mar 2015 - Dec 2024; all panel nodes Jan 2017 - Nov 2024"
  $PY -m src.data.miso_lmp_hist --start 2015-03 --end 2024-12
  $PY -m src.data.miso_lmp_hist --panel --start 2017-01 --end 2024-11
}

derive() {
  step "Notebook 08: pre-registered node-wind confirmation"
  $PY scripts/node_wind_confirm.py
  step "Notebook 09: congestion-spread development, then pre-registered confirmation"
  $PY scripts/congestion_spread_dev.py
  $PY scripts/congestion_spread_confirm.py
  step "Notebook 10: Iowa node sample + structural ceiling, then development walk-forward"
  $PY scripts/structural_ceiling_check.py
  $PY scripts/structural_dev_run.py 2024-11 dev
  step "Notebook 11: 2017-2026 node features, design comparison, pre-registered 2019-2022 backcast"
  $PY scripts/build_node_features_long.py
  $PY scripts/tail_design_run.py
  $PY scripts/backcast_2019_2022.py
  step "Forward-test runner self-check (reproduces the registered backcast exactly)"
  $PY scripts/forward_test_pair_rule.py --end 2022-12 --dry-run
  rm -f data/processed/forward_pair_preds_to_2022-12.parquet
}

notebooks() {
  for nb in notebooks/[0-9][0-9]_*.ipynb; do
    step "execute $nb"
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "$nb"
  done
}

case "${1:-}" in
  data) data ;;
  derive) derive ;;
  notebooks) notebooks ;;
  all) data; derive; notebooks ;;
  *) echo "usage: $0 {data|derive|notebooks|all}"; exit 1 ;;
esac
step "done"
