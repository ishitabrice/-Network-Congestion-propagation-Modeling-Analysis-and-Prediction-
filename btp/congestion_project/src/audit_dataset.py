"""
Step 2c: check the dataset before trusting it. Five automatic checks; writes
results/audit_report.txt and exits non-zero if any check fails.

    python3 src/audit_dataset.py --data data/sweep_out_v2/dataset_all_runs.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

C_BYTES_PER_S = 10e6 / 8
T_MIN = 3.0
N_FLOWS = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sweep_out_v2/dataset_all_runs.csv")
    ap.add_argument("--out", default="results/audit_report.txt")
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    lines, ok_all = [], True

    def report(name, ok, detail):
        nonlocal ok_all
        ok_all &= bool(ok)
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}\n       {detail}")

    lines.append(f"Dataset: {a.data}")
    lines.append(f"{len(df)} rows x {df.shape[1]} columns, {df.run_id.nunique()} runs, "
                 f"splits: {df.groupby('split').run_id.nunique().to_dict()}\n")

    # 1. RED is really acting early (not just a full-buffer drop-tail)
    early, total = df.drops_early.sum(), df.drops.sum()
    frac = early / max(total, 1)
    report("1. RED is really working (most drops are early drops)", frac >= 0.5,
           f"{frac:.0%} of {int(total)} drops are RED early drops "
           f"(the rest are forced or buffer-overflow drops)")

    # 2. Labels are balanced in every run
    pos = df.groupby("run_id").congestion_future.mean()
    report("2. Labels are balanced in every run", (pos.min() > 0.05) and (pos.max() < 0.95),
           f"positive rate per run: min {pos.min():.0%}, median {pos.median():.0%}, "
           f"max {pos.max():.0%}")

    # 3. Burst estimate is unbiased when the burst is OFF
    st = df[(df.time >= T_MIN) & df.b_hat_Bps.notna()]
    off = st[st.b_true_Bps == 0]
    bias = off.b_hat_Bps.mean()
    report("3. Burst estimate is unbiased when bursts are off", abs(bias) < 0.1 * C_BYTES_PER_S,
           f"mean B_hat with no burst = {bias:,.0f} B/s ({bias / C_BYTES_PER_S:+.1%} of C); "
           f"tolerance +/-10% of C")

    # 4. Burst estimate tracks the real burst
    r = np.corrcoef(st.b_hat_Bps, st.b_true_Bps)[0, 1]
    per_run = st.groupby("run_id")[["b_hat_Bps", "b_true_Bps"]].apply(
        lambda g: g.b_hat_Bps.corr(g.b_true_Bps))
    report("4. Burst estimate tracks the true burst B(t)", r >= 0.3,
           f"correlation(B_hat, B_true) = {r:.2f} pooled; per run min {per_run.min():.2f}, "
           f"median {per_run.median():.2f}")

    # 5. Every TCP flow is traced in every run
    cw = [f"cwnd_bytes_{i}" for i in range(N_FLOWS)]
    rt = [f"rtt_sec_{i}" for i in range(N_FLOWS)]
    missing = st[cw + rt].isna().groupby(st.run_id).any().any(axis=1)
    report(f"5. All {N_FLOWS} TCP flows are traced in every run", not missing.any(),
           f"runs with a missing flow trace after t={T_MIN}s: "
           f"{list(missing[missing].index) or 'none'}")

    lines.append(f"\nOVERALL: {'ALL CHECKS PASSED' if ok_all else 'SOME CHECKS FAILED'}")
    text = "\n".join(lines)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n")
    print(text)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
