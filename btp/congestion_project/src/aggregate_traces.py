"""
Step 2a: one run's raw ns-3 traces -> evenly spaced 20 ms rows (fluid_binned_series.csv).

Run inside a run directory (sweep_runner.py does this for you):
    python3 aggregate_traces.py cfg00_s1

Rule used everywhere: every input column only uses the past (up to the end of
its 20 ms bin), the label only uses the future. Mixing these up is leakage.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

# ---- Config (keep in sync with the ns-3 run) --------------------------------
BOTTLENECK_BPS = 10e6              # must match --bottleneckBw
C_BYTES_PER_S = BOTTLENECK_BPS / 8.0
DT = 0.02                          # 20 ms bins
HORIZON_STEPS = 5                  # 100 ms lookahead
MIN_TH_BYTES = 5000.0              # RED MinTh
MAX_TH_BYTES = 15000.0             # RED MaxTh
MEAN_PKT = 1000.0                  # RED MeanPktSize
WIRE_FACTOR = 1052 / 1000          # TCP: 1000 B payload + 20 IP + 20 TCP + 12 timestamps
UDP_WIRE_FACTOR = 1028 / 1000      # UDP: 1000 B payload + 20 IP + 8 UDP
N_FLOWS = 3
BURST_GAP = 0.010                  # a >10 ms silence ends a UDP ON period
RUN_ID = sys.argv[1] if len(sys.argv) > 1 else "run0"

params = {}
if os.path.exists("run_params.json"):
    params = json.load(open("run_params.json"))
QW = float(params.get("qw", 0.02))
SIM_TIME = params.get("simTime")


def load(path, cols):
    # Fail loudly: a silent empty fallback would produce a garbage dataset.
    if not os.path.exists(path):
        sys.exit(f"Missing required file: {path}")
    df = pd.read_csv(path)
    missing = set(cols) - set(df.columns)
    if missing:
        sys.exit(f"{path} is missing columns {missing}")
    return df


q_raw = load("queue_depth.csv", ["time", "bytes"])
drop_raw = load("drops.csv", ["time", "dropped", "reason"])
cwnd_raw = load("cwnd.csv", ["time", "flow", "cwnd_bytes"])
rtt_raw = load("rtt.csv", ["time", "flow", "rtt_sec"])
burst_raw = load("burst.csv", ["time", "bytes"])

# ---- Grid: bin i covers (i*DT, (i+1)*DT]; row time = END of the window -------
T_MAX = float(SIM_TIME) if SIM_TIME else float(np.ceil(q_raw["time"].max()))
n_bins = int(round(T_MAX / DT))
time_end = (np.arange(n_bins) + 1) * DT


def bin_index(times):
    idx = np.ceil(np.asarray(times) / DT - 1e-9).astype(int) - 1
    return np.clip(idx, 0, n_bins - 1)


# ---- Queue: last-in-bin (state) and max-in-bin (peak) ------------------------
q_raw["bin"] = bin_index(q_raw["time"].values)
g = q_raw.groupby("bin")["bytes"]
q_last = g.last().reindex(range(n_bins)).ffill().fillna(0.0)
q_prev = np.r_[0.0, q_last.values[:-1]]                # state carried into bin
q_max_ev = g.max().reindex(range(n_bins))
q_max = np.maximum(q_max_ev.fillna(q_last).values, q_prev)
q_last = q_last.values

# ---- Drops: SAME end-aligned bins as the queue -------------------------------
dbin = bin_index(drop_raw["time"].values)
drops = np.bincount(dbin, minlength=n_bins)[:n_bins]
drops_early = np.bincount(dbin[drop_raw["reason"].values == "early"], minlength=n_bins)[:n_bins]

# ---- RED's average queue x_hat: replay ns-3's estimator on every arrival -----
# RedQueueDisc::DoEnqueue: avg = avg*(1-qW)^(m+1) + qW*bytes_in_queue, where m is
# the number of packets the link could have sent while the queue sat idle.
tq, vq = q_raw["time"].values, q_raw["bytes"].values.astype(float)
vprev = np.r_[0.0, vq[:-1]]
inc = vq > vprev                                       # enqueue = queue grew
t_arr = np.r_[tq[inc], drop_raw["time"].values]
qi = np.searchsorted(tq, drop_raw["time"].values, side="right") - 1
q_at_drop = np.where(qi >= 0, vq[np.clip(qi, 0, None)], 0.0)
q_arr = np.r_[vprev[inc], q_at_drop]
order = np.argsort(t_arr, kind="stable")
t_arr, q_arr = t_arr[order], q_arr[order]
zero_t = tq[vq == 0]
idle_idx = np.searchsorted(zero_t, t_arr, side="right") - 1
ptc = C_BYTES_PER_S / MEAN_PKT
avg_after = np.empty(len(t_arr))
avg = 0.0
for k in range(len(t_arr)):
    m = 0
    if q_arr[k] == 0 and idle_idx[k] >= 0:
        m = int(ptc * (t_arr[k] - zero_t[idle_idx[k]]))
    avg = avg * (1.0 - QW) ** (m + 1) + QW * q_arr[k]
    avg_after[k] = avg


# ---- Zero-order hold (previous value): no peeking into the future ------------
def zoh(t, v, times):
    idx = np.searchsorted(t, times, side="right") - 1
    out = v[np.clip(idx, 0, None)].astype(float) if len(v) else np.full(len(times), np.nan)
    out[idx < 0] = np.nan                              # before first sample
    return out


x_hat = zoh(t_arr, avg_after, time_end)
x_hat[np.isnan(x_hat)] = 0.0

cwnd = np.full((N_FLOWS, n_bins), np.nan)
rtt = np.full((N_FLOWS, n_bins), np.nan)
for f in range(N_FLOWS):
    c = cwnd_raw[cwnd_raw.flow == f]
    r = rtt_raw[(rtt_raw.flow == f) & (rtt_raw.rtt_sec > 0)]
    cwnd[f] = zoh(c.time.values, c.cwnd_bytes.values, time_end)
    rtt[f] = zoh(r.time.values, r.rtt_sec.values, time_end)

# ---- TCP send rate, empirical derivative, MGT drift, residual B_hat(t) -------
valid = ~np.isnan(cwnd) & ~np.isnan(rtt)
with np.errstate(divide="ignore", invalid="ignore"):
    per_flow = np.where(valid, cwnd / rtt, 0.0)
tcp_rate = WIRE_FACTOR * per_flow.sum(axis=0)          # wire bytes per second
tcp_active = valid.any(axis=0)

dq_dt = (q_last - q_prev) / DT
# The MGT queue equation drains at C * 1{q>0}. Assuming a full C in every bin is
# wrong whenever the queue empties part-way through a bin (the link idles), and that
# showed up as a fake positive burst. The router knows exactly how many bytes it sent,
# so we use the measured departure rate for the drain term instead.
dec = np.minimum(vq - vprev, 0.0)                      # every dequeue shrinks the queue
drain = -np.bincount(bin_index(tq), weights=dec, minlength=n_bins)[:n_bins] / DT
mgt = tcp_rate - drain
mgt = np.where(tcp_active, mgt, np.nan)                # no flow yet -> undefined
b_hat = dq_dt - mgt

# ---- Ground-truth burst B(t) and the burst ON/OFF state ----------------------
bt = burst_raw["time"].values
b_true = np.bincount(bin_index(bt), weights=burst_raw["bytes"].values,
                     minlength=n_bins)[:n_bins] * UDP_WIRE_FACTOR / DT if len(bt) else np.zeros(n_bins)
# ON periods: runs of packets separated by gaps shorter than BURST_GAP
if len(bt):
    new_period = np.r_[True, np.diff(bt) > BURST_GAP]
    start_of = np.maximum.accumulate(np.where(new_period, np.arange(len(bt)), 0))
    period_start = bt[start_of]
    li = np.searchsorted(bt, time_end, side="right") - 1   # last packet at/before t
    has = li >= 0
    last_t = np.where(has, bt[np.clip(li, 0, None)], -np.inf)
    burst_on = has & (time_end - last_t <= BURST_GAP)
    on_age = time_end - np.where(has, period_start[np.clip(li, 0, None)], 0.0)
    off_age = np.where(has, time_end - last_t, time_end)
    burst_age = np.where(burst_on, on_age, off_age)
else:
    burst_on = np.zeros(n_bins, bool)
    burst_age = time_end.copy()

# ---- Label: any breach in the NEXT H bins (i+1 .. i+H) -----------------------
flag = ((q_max >= MAX_TH_BYTES) | (drops > 0)).astype(int)
cs = np.r_[0, np.cumsum(flag)]
future = np.full(n_bins, np.nan)
for_i = np.arange(n_bins - HORIZON_STEPS)
future[for_i] = (cs[for_i + 1 + HORIZON_STEPS] - cs[for_i + 1]) > 0

cols = {
    "run_id": RUN_ID,
    "time": np.round(time_end, 4),
    "q_bytes": q_last,
    "q_kb": q_last / 1000.0,
    "q_bytes_max": q_max,
    "q_kb_max": q_max / 1000.0,
    "x_hat": x_hat,
    "drops": drops,
    "drops_early": drops_early,
    "flag_now": flag,
}
for f in range(N_FLOWS):
    cols[f"cwnd_bytes_{f}"] = cwnd[f]
for f in range(N_FLOWS):
    cols[f"rtt_sec_{f}"] = rtt[f]
cols.update({
    "tcp_rate_Bps": np.where(tcp_active, tcp_rate, np.nan),
    "drain_Bps": drain,
    "dq_dt_Bps": dq_dt,
    "dq_dt_mgt_Bps": mgt,
    "b_hat_Bps": b_hat,
    "b_true_Bps": b_true,
    "burst_on": burst_on.astype(int),
    "burst_age_s": np.round(burst_age, 6),
    "congestion_future": future,
})
df = pd.DataFrame(cols)
# Last H rows have no complete lookahead window -> label unknown, drop them.
df = df.iloc[:-HORIZON_STEPS].copy()
df["congestion_future"] = df["congestion_future"].astype(int)

df.to_csv("fluid_binned_series.csv", index=False)
n_drop = int(df["drops"].sum())
print(f"{RUN_ID}: {len(df)} rows, positives {df['congestion_future'].sum()}, drops {n_drop} "
      f"(early {int(df['drops_early'].sum())})")
print(f"b_hat (valid rows) mean={df['b_hat_Bps'].mean():.0f} "
      f"std={df['b_hat_Bps'].std():.0f} B/s; corr with true B(t) = "
      f"{df[['b_hat_Bps', 'b_true_Bps']].dropna().corr().iloc[0, 1]:.2f}")
