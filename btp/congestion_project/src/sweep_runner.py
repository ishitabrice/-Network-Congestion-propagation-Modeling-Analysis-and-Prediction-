"""
Step 2b: run the ns-3 sim over a grid of burstiness settings x seeds, aggregate
every run, and build ONE multi-run dataset (with run_id + params + split).

Usage (from congestion_project/; aggregate_traces.py must sit next to this file):
    python3 src/sweep_runner.py --out data/sweep_out_v2 --seeds 1 2 3 4 5 --workers 4
"""
import argparse
import itertools
import json
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
AGG = HERE / "aggregate_traces.py"

# ---- Burstiness grid (edit freely). 3*2*2*2 = 24 configs ---------------------
GRID = {
    "paretoMeanOn":  [0.3, 0.6, 1.0],  # seconds
    "paretoMeanOff": [1.5, 3.0],       # seconds
    "paretoShape":   [1.3, 1.6],       # lower = heavier tail = burstier
    "burstBw":       ["6Mbps", "8Mbps"],
}
QW = 0.02                              # RED queue weight passed to every run
REAGGREGATE = False


def make_configs():
    keys = list(GRID)
    return [dict(zip(keys, vals)) for vals in itertools.product(*GRID.values())]


def split_of(run_id):
    """Deterministic split BY RUN (never by row): ~70/15/15 train/val/test."""
    h = zlib.crc32(run_id.encode()) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def run_one(job):
    run_id, cfg, seed, ns3, sim, sim_time, outroot = job
    rundir = outroot / run_id
    rundir.mkdir(parents=True, exist_ok=True)
    result = rundir / "fluid_binned_series.csv"
    if REAGGREGATE and (rundir / "burst.csv").exists():
        result.unlink(missing_ok=True)        # keep the ns-3 traces, redo only Step 2a
        return run_id, aggregate(run_id, rundir)
    if result.exists():                       # resumable
        return run_id, "cached"
    params = dict(cfg, seed=seed, simTime=sim_time, qw=QW)
    (rundir / "run_params.json").write_text(json.dumps(params, indent=1))
    args = " ".join(f"--{k}={v}" for k, v in cfg.items())
    prog = f"{sim} --seed={seed} --simTime={sim_time} --qw={QW} {args}"
    r = subprocess.run([ns3, "run", "--no-build", prog, f"--cwd={rundir}"],
                       capture_output=True, text=True)
    (rundir / "ns3.log").write_text(r.stdout + "\n" + r.stderr)
    if r.returncode != 0:
        return run_id, f"NS3 FAILED (see {rundir/'ns3.log'})"
    return run_id, aggregate(run_id, rundir)


def aggregate(run_id, rundir):
    a = subprocess.run([sys.executable, str(AGG), run_id], cwd=rundir,
                       capture_output=True, text=True)
    (rundir / "aggregate.log").write_text(a.stdout + "\n" + a.stderr)
    if a.returncode != 0:
        return f"AGGREGATE FAILED (see {rundir/'aggregate.log'})"
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns3", default=str(Path.home() / "ns-3-dev" / "ns3"))
    ap.add_argument("--sim", default="red_fluid_sim")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--simTime", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="data/sweep_out_v2")
    ap.add_argument("--reaggregate", action="store_true",
                    help="re-run aggregate_traces.py on existing traces (no new simulations)")
    a = ap.parse_args()
    global REAGGREGATE
    REAGGREGATE = a.reaggregate
    outroot = Path(a.out).resolve()

    configs = make_configs()
    jobs = []
    for ci, cfg in enumerate(configs):
        for seed in a.seeds:
            jobs.append((f"cfg{ci:02d}_s{seed}", cfg, seed, a.ns3, a.sim, a.simTime, outroot))
    print(f"{len(configs)} configs x {len(a.seeds)} seeds = {len(jobs)} runs", flush=True)

    bad = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for run_id, status in ex.map(run_one, jobs):
            print(f"  {run_id}: {status}", flush=True)
            if status not in ("ok", "cached"):
                bad.append((run_id, status))
    if bad:
        print(f"\n{len(bad)} runs failed; fix them (or rerun - finished runs are cached).")

    # ---- Consolidate with schema validation ----------------------------------
    frames, schema = [], None
    for ci, cfg in enumerate(configs):
        for seed in a.seeds:
            run_id = f"cfg{ci:02d}_s{seed}"
            f = outroot / run_id / "fluid_binned_series.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f)
            if schema is None:
                schema = list(df.columns)
            elif list(df.columns) != schema:
                sys.exit(f"Schema drift in {run_id}: {list(df.columns)} != {schema}")
            df["cfg"] = ci
            for k, v in cfg.items():
                df[k] = v
            df["seed"] = seed
            df["split"] = split_of(run_id)
            frames.append(df)
    if not frames:
        sys.exit("No successful runs to consolidate.")
    big = pd.concat(frames, ignore_index=True)
    big.to_csv(outroot / "dataset_all_runs.csv", index=False)
    per_run = big.groupby("run_id").agg(split=("split", "first"),
                                        pos_rate=("congestion_future", "mean"),
                                        drops=("drops", "sum"))
    print(f"\nWrote {outroot/'dataset_all_runs.csv'}: {len(big)} rows x {big.shape[1]} columns, "
          f"{big.run_id.nunique()} runs")
    print(big.groupby("split").run_id.nunique().rename("runs per split").to_string())
    print(f"positive-label rate across runs: min {per_run.pos_rate.min():.3f}, "
          f"max {per_run.pos_rate.max():.3f}")


if __name__ == "__main__":
    main()
