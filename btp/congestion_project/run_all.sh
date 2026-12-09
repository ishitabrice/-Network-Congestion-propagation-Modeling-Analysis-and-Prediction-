#!/usr/bin/env bash
# Re-run the whole BTP pipeline from scratch, in order. Finished sweep runs are skipped.
# Usage (inside Ubuntu):  cd ~/ns-3-dev/congestion_project && ./run_all.sh
#   ./run_all.sh --skip-zoo      skip the six-model comparison (LSTM/TCN take the longest)
set -euo pipefail
cd "$(dirname "$0")"
NS3_DIR="${NS3_DIR:-$HOME/ns-3-dev}"
PY=".venv/bin/python"
[ -x "$PY" ] || PY=python3
DATA=data/sweep_out_v2/dataset_all_runs.csv
SKIP_ZOO=0; [ "${1:-}" = "--skip-zoo" ] && SKIP_ZOO=1
step() { echo; echo "=== $* ==="; }

step "1. build the simulator"
(cd "$NS3_DIR" && ./ns3 build red_fluid_sim)

step "2. sweep: 24 burst settings x 5 seeds = 120 runs"
$PY src/sweep_runner.py --ns3 "$NS3_DIR/ns3" --out data/sweep_out_v2 --workers 6

step "3. audit the dataset"
$PY src/audit_dataset.py --data $DATA

step "4. fluid model fit (RQ1)"
$PY src/burst_forecast.py --data $DATA --out results/burst
$PY src/mgt_ode.py --data $DATA --out results/mgt_phys --legacy-out results/legacy --check-radau

step "5. prediction contest (RQ2): both splits, three horizons"
$PY src/baselines.py --data $DATA --split run --horizon 5  --out results/baselines_run_h5
$PY src/baselines.py --data $DATA --split cfg --horizon 5  --out results/baselines_cfg_h5
$PY src/baselines.py --data $DATA --split run --horizon 3  --out results/baselines_run_h3 --boot 200
$PY src/baselines.py --data $DATA --split run --horizon 10 --out results/baselines_run_h10 --boot 200

if [ $SKIP_ZOO -eq 0 ]; then
  step "6. six-model comparison (both splits)"
  $PY src/model_zoo.py --data $DATA --split run --out results/model_zoo_run
  $PY src/model_zoo.py --data $DATA --split cfg --out results/model_zoo_cfg
fi

step "7. figures and tables"
$PY src/make_figures.py
echo; echo "Done. Figures and report_tables.md are in results/figures/"
