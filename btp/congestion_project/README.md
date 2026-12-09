# BTP congestion project: code

This folder is the full pipeline from "BTP Semester 1: What We Did and Why". Each step
reads the previous step's output, so if you change the simulator, re-run everything after it.

The working copy lives in Ubuntu at `~/ns-3-dev/congestion_project` (the simulator itself
must sit in `~/ns-3-dev/scratch/`, because ns-3 only builds programs from there). This
Windows folder is the source; `sync_to_ubuntu.sh` copies it across.

## Files

| Step | File | What it does |
|---|---|---|
| 1 | `scratch/red_fluid_sim.cc` | ns-3 dumbbell: 3 TCP CUBIC flows (RTT 48/64/124 ms, started 0.4 s apart) + 1 Pareto ON/OFF UDP burst, 10 Mbps bottleneck, RED in byte mode (25 KB buffer, MinTh 5 KB, MaxTh 15 KB, QW 0.02). Writes queue, drops (with reason and protocol), per-flow cwnd and RTT, and every burst packet. |
| 2a | `src/aggregate_traces.py` | One run's traces to 20 ms rows: queue (last and max), RED average `x_hat`, drops, cwnd/RTT per flow, TCP rate, burst estimate `b_hat`, true burst `b_true`, burst ON/OFF state and age, and the label `congestion_future` (any breach in the next 100 ms). |
| 2b | `src/sweep_runner.py` | 24 burst settings x 5 seeds = 120 runs, then one dataset with a train/val/test split by run. Resumable. `--reaggregate` redoes step 2a without re-simulating. |
| 2c | `src/audit_dataset.py` | Five checks before anything is trusted. Writes `results/audit_report.txt`. |
| 3 | `src/mgt_ode.py` | MGT fluid model with the burst term B(t). Physical version (1 fitted number, rho) vs the old 3-number fit. RK4 with numba, Radau cross-check. |
| 4 | `src/burst_forecast.py` | Pareto fit of the burst ON/OFF periods and burst forecasts (none / hold / Pareto / oracle). |
| 4 | `src/baselines.py` | The prediction contest: simple rules, Holt, AR(6), fluid model variants, XGBoost variants. Same rules for all; bootstrap paired differences. |
| 5 | `src/model_zoo.py` | Logistic regression, random forest, XGBoost, MLP, LSTM, TCN on identical data. |
| 6 | `src/make_figures.py` | All figures and `report_tables.md`, generated from the result files. |
| | `run_all.sh` | Runs steps 1 to 6 in order. |

## Running it

Inside Ubuntu:

```bash
bash /mnt/c/Users/rames/OneDrive/Desktop/btp/congestion_project/sync_to_ubuntu.sh
cd ~/ns-3-dev/congestion_project
./run_all.sh
```

`./run_all.sh --skip-zoo` skips step 5 (the LSTM and TCN are the slow part). The Python
packages (scikit-learn, xgboost-cpu, numba, torch CPU) are in `.venv` inside the project;
`run_all.sh` uses it automatically. To run a single script by hand:

```bash
.venv/bin/python src/baselines.py --split cfg --horizon 5 --out results/baselines_cfg_h5
```

Output layout:

```
data/sweep_out_v2/<run_id>/      raw ns-3 traces + fluid_binned_series.csv per run
data/sweep_out_v2/dataset_all_runs.csv
results/audit_report.txt
results/mgt_phys/, results/legacy/        fluid model fits
results/burst/                            Pareto fit and burst-forecast accuracy
results/baselines_{run,cfg}_h5/, baselines_run_h3/, baselines_run_h10/
results/model_zoo_{run,cfg}/
results/figures/                          F1..F9 and report_tables.md
logs/                                     console output of each step
```

## Things that differ from the PDF, and why

- **Folder.** The PDF says `~/ns-3`; your working tree is `~/ns-3-dev`, so everything uses
  that. Your earlier single-flow simulator is kept as `scratch/red_fluid_sim_v1.cc.bak` and
  your old `~/ns-3-dev/sweep_out/` is untouched.
- **Drain term in B_hat.** The PDF clamps the MGT drift when the queue is empty. That only
  fixes bins where the queue is empty for the whole 20 ms. When the queue empties part-way
  through a bin, the link idles but the equation still assumes it drained at the full 10
  Mbps, and that shows up as a fake burst (+32% of C in those bins; the audit's check 3
  failed at +10.8%). The aggregator now uses the router's measured departure rate for the
  `C * 1{q>0}` term. Bias with no burst is now +2% of C. This adds one column, `drain_Bps`,
  so the dataset has 32 columns, not 31.
- **Pareto fit.** One Pareto fitted to all training runs pooled together gives a meaningless
  tail exponent (k = 1.01), because the 24 settings have very different scales. The shape k
  is now the median of the per-setting fits, and the scale is learned online in each run
  from that run's own finished ON/OFF periods (past only).
- **Fluid model details.** ns-3's RED spaces its drops evenly instead of dropping each
  packet independently, which roughly doubles the per-packet drop rate (`2p/(1+p)`); the
  model includes that as a known fact, not a fitted number. TCP reacts to the loss one RTT
  later (a delay buffer). For the fit, the model is re-synchronised to the measured state
  every 2 s and driven by the true burst B(t).
- **Fitted rho.** On this data rho comes out near 0.53 (16% window cut per loss event), not
  1.40. The cwnd traces agree with it: the median window kept after a cut is 0.83, against
  0.84 from the model. Window growth measured in the traces is 0.52 packets per RTT, against
  0.53 from CUBIC's TCP-friendly formula.
- **Radau check.** The burst input jumps every 20 ms, and an implicit solver run straight
  across those jumps disagrees with RK4 by over 1 KB. Restarting Radau at each jump (the
  normal way to handle piecewise inputs) brings the difference down to a few bytes.
- **False alarms per minute** counts alarm episodes (a stretch of continuous alarm with no
  congestion in the next 100 ms anywhere inside it), not individual 20 ms rows.

All numbers in the report should be taken from `results/figures/report_tables.md`, which is
regenerated every time `make_figures.py` runs.
