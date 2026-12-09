"""
Step 3 (RQ1): the Misra-Gong-Towsley fluid model, extended with a burst term B(t).

    dW_i/dt = alpha / R_i(q) - rho (1 - beta) W_i lambda_i(t - R_i)
    dq/dt   = WIRE * MSS * sum_i W_i / R_i(q) * (1 - p) + B(t) (1 - p) - C      (0 <= q <= BUF)
    dx/dt   = K (q - x)                                    (RED's EWMA average)
    R_i(q)  = a_i + q / C,     lambda_i = min(W_i / R_i * p, 1 / R_i)

Physical model: everything fixed from ns-3 / CUBIC, ONE fitted number (rho).
Legacy model:   textbook NewReno MGT with 3 free numbers (max_p, rho, extra delay);
                kept only to show how free numbers "cheat".

    python3 src/mgt_ode.py --data data/sweep_out_v2/dataset_all_runs.csv \
        --out results/mgt_phys --legacy-out results/legacy --check-radau

The module also exposes fluid_forecast(...) used by baselines.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize, minimize_scalar

# ---- Known physical constants (NOT fitted) ------------------------------------
C = 10e6 / 8                  # bottleneck, bytes/s
MSS = 1000.0                  # TCP payload bytes per segment
WIRE_FACTOR = 1052 / 1000     # headers counted by the queue
BUF = 25000.0                 # RED MaxSize (bytes)
MIN_TH, MAX_TH = 5000.0, 15000.0
MAXP_NS3 = 0.02               # 1 / LInterm(50)
QW = 0.02
K_EWMA = -np.log(1 - QW) * C / 1000.0   # per-arrival EWMA -> continuous rate (1/s)
CUBIC_BETA = 0.7              # CUBIC keeps 70% of cwnd on loss
ALPHA_FRIENDLY = 3 * (1 - CUBIC_BETA) / (1 + CUBIC_BETA)   # = 0.53 pkts / RTT
DT_STEP = 0.0005              # RK4 step (s)
DT_BIN = 0.02
NH = 800                      # loss-history ring: 0.4 s at DT_STEP
N_FLOWS = 3
T_MIN = 3.0
SEG = 2.0                     # re-synchronise the model to the measured state every 2 s

# param vector: alpha, beta, rho, maxp, d0, cap(0/1), delayed(0/1), uniform(0/1)
PHYS_FIXED = dict(alpha=ALPHA_FRIENDLY, beta=CUBIC_BETA, maxp=MAXP_NS3, d0=0.0,
                  cap=1.0, delayed=1.0, uniform=1.0)


def phys_params(rho):
    p = PHYS_FIXED
    return np.array([p["alpha"], p["beta"], rho, p["maxp"], p["d0"], p["cap"], p["delayed"],
                     p["uniform"]])


def legacy_params(maxp, rho, d0):
    # Textbook MGT: NewReno (alpha 1, beta 0.5), loss rate = W/R * p, no delay cap
    return np.array([1.0, 0.5, rho, maxp, d0, 0.0, 1.0, 0.0])


@njit(cache=True)
def red_p(x, maxp, uniform):
    """Gentle RED drop probability for average queue x (bytes)."""
    if x < MIN_TH:
        pb = 0.0
    elif x < MAX_TH:
        pb = maxp * (x - MIN_TH) / (MAX_TH - MIN_TH)
    elif x < 2 * MAX_TH:
        pb = maxp + (1 - maxp) * (x - MAX_TH) / MAX_TH
    else:
        pb = 1.0
    if uniform > 0.5:
        # ns-3 spaces drops uniformly (count-based), which roughly doubles the
        # per-packet drop rate compared with independent drops at prob pb.
        pb = 2 * pb / (1 + pb)
    return min(pb, 1.0)


@njit(cache=True)
def deriv(W, q, x, a, B, p_del, prm, out):
    """Right-hand side. W: pkts per flow; q, x: bytes. p_del[i]: loss prob one RTT ago."""
    alpha, beta, rho, maxp, d0, cap, uniform = prm[0], prm[1], prm[2], prm[3], prm[4], prm[5], prm[7]
    nf = W.shape[0]
    p = red_p(x, maxp, uniform)
    inflow = B
    for i in range(nf):
        if a[i] > 0:
            inflow += WIRE_FACTOR * MSS * W[i] / (a[i] + d0 + q / C)
    # buffer-full overflow adds to the loss seen by everyone
    p_ov = 0.0
    if q >= BUF - 1.0 and inflow * (1 - p) > C:
        p_ov = 1.0 - C / (inflow * (1 - p))
    ploss = 1.0 - (1.0 - p) * (1.0 - p_ov)
    for i in range(nf):
        if a[i] <= 0:
            out[i] = 0.0
            continue
        R = a[i] + d0 + q / C
        lam = W[i] / R * p_del[i]
        if cap > 0.5 and lam > 1.0 / R:
            lam = 1.0 / R                      # at most one window cut per RTT
        out[i] = alpha / R - rho * (1 - beta) * W[i] * lam
        if W[i] <= 1.0 and out[i] < 0:
            out[i] = 0.0
    dq = inflow * (1 - ploss) - C
    if q <= 0 and dq < 0:
        dq = 0.0
    if q >= BUF and dq > 0:
        dq = 0.0
    out[nf] = dq
    out[nf + 1] = K_EWMA * (q - x)
    return ploss, inflow


@njit(cache=True)
def simulate(W0, a, q0, x0, p_hist_bins, B_bins, prm, track):
    """Integrate len(B_bins) bins of 20 ms from the given state.
    p_hist_bins: measured loss fraction in past bins, most recent first.
    Returns q at each bin end, max q per bin, TCP rate at bin end, expected drops per bin."""
    nf = W0.shape[0]
    nb = B_bins.shape[0]
    spb = int(round(DT_BIN / DT_STEP))
    ring = np.empty(NH)
    nhb = p_hist_bins.shape[0]
    for k in range(NH):                       # k steps in the past
        j = min(int(k * DT_STEP / DT_BIN), nhb - 1)
        ring[k] = p_hist_bins[j] if nhb > 0 else 0.0
    head = 0                                  # ring[head] = most recent
    W = W0.copy()
    q, x = q0, x0
    y = np.empty(nf + 2)
    k1 = np.empty(nf + 2); k2 = np.empty(nf + 2); k3 = np.empty(nf + 2); k4 = np.empty(nf + 2)
    p_del = np.empty(nf)
    q_end = np.empty(nb); q_mx = np.empty(nb); rate = np.empty(nb); edrops = np.zeros(nb)
    for b in range(nb):
        B = B_bins[b]
        qm = q
        for s in range(spb):
            for i in range(nf):
                if prm[6] > 0.5 and a[i] > 0:
                    d = int((a[i] + prm[4] + q / C) / DT_STEP)
                    if d > NH - 1:
                        d = NH - 1
                    p_del[i] = ring[(head + d) % NH]
                else:
                    p_del[i] = red_p(x, prm[3], prm[7])
            ploss, inflow = deriv(W, q, x, a, B, p_del, prm, k1)
            for i in range(nf):
                y[i] = W[i] + 0.5 * DT_STEP * k1[i]
            deriv(y[:nf], q + 0.5 * DT_STEP * k1[nf], x + 0.5 * DT_STEP * k1[nf + 1], a, B, p_del, prm, k2)
            for i in range(nf):
                y[i] = W[i] + 0.5 * DT_STEP * k2[i]
            deriv(y[:nf], q + 0.5 * DT_STEP * k2[nf], x + 0.5 * DT_STEP * k2[nf + 1], a, B, p_del, prm, k3)
            for i in range(nf):
                y[i] = W[i] + DT_STEP * k3[i]
            deriv(y[:nf], q + DT_STEP * k3[nf], x + DT_STEP * k3[nf + 1], a, B, p_del, prm, k4)
            for i in range(nf):
                W[i] += DT_STEP / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])
                if W[i] < 1.0 and a[i] > 0:
                    W[i] = 1.0
            q += DT_STEP / 6 * (k1[nf] + 2 * k2[nf] + 2 * k3[nf] + k4[nf])
            x += DT_STEP / 6 * (k1[nf + 1] + 2 * k2[nf + 1] + 2 * k3[nf + 1] + k4[nf + 1])
            q = min(max(q, 0.0), BUF)
            if q > qm:
                qm = q
            edrops[b] += ploss * inflow * DT_STEP / 1040.0
            head -= 1
            if head < 0:
                head += NH
            ring[head] = ploss
        q_end[b] = q
        q_mx[b] = qm
        r = 0.0
        for i in range(nf):
            if a[i] > 0:
                r += WIRE_FACTOR * MSS * W[i] / (a[i] + prm[4] + q / C)
        rate[b] = r
    return q_end, q_mx, rate, edrops


# ---- Data helpers ---------------------------------------------------------------
def loss_fraction(df):
    """Measured per-bin loss fraction (what the model's delayed loss signal starts from)."""
    pk = (df.tcp_rate_Bps.fillna(0) * DT_BIN / 1052 + df.b_true_Bps * DT_BIN / 1028).clip(lower=1)
    return (df.drops / pk).clip(0, 1).values


def run_arrays(g):
    g = g.sort_values("time")
    cw = np.stack([g[f"cwnd_bytes_{i}"].values for i in range(N_FLOWS)], 1) / MSS
    rt = np.stack([g[f"rtt_sec_{i}"].values for i in range(N_FLOWS)], 1)
    st = g.time.values >= T_MIN
    a = np.nanmin(np.where(st[:, None], rt, np.nan), axis=0)   # propagation RTT per flow
    return dict(t=g.time.values, q=g.q_bytes.values.astype(float), x=g.x_hat.values.astype(float),
                W=np.nan_to_num(cw, nan=0.0), a=np.nan_to_num(a, nan=0.0),
                B=g.b_true_Bps.values.astype(float), rate=g.tcp_rate_Bps.values,
                ploss=loss_fraction(g))


def segment_run(r, prm, seg=SEG):
    """Re-sync to the measured state every `seg` seconds, integrate with the true B(t)."""
    t = r["t"]
    n = len(t)
    q_pred = np.full(n, np.nan)
    rate_pred = np.full(n, np.nan)
    nseg = int(round(seg / DT_BIN))
    i0 = int(np.searchsorted(t, T_MIN - 1e-9))
    while i0 + 1 < n:
        i1 = min(i0 + nseg, n - 1)
        hist = r["ploss"][max(0, i0 - 19):i0 + 1][::-1].copy()
        qe, _, rate, _ = simulate(r["W"][i0].copy(), r["a"], r["q"][i0], r["x"][i0], hist,
                                  r["B"][i0 + 1:i1 + 1].copy(), prm, False)
        q_pred[i0 + 1:i1 + 1] = qe
        rate_pred[i0 + 1:i1 + 1] = rate
        i0 = i1
    return q_pred, rate_pred


def fit_loss(runs, prm):
    se, n = 0.0, 0
    for r in runs:
        qp, _ = segment_run(r, prm)
        m = ~np.isnan(qp)
        se += np.sum((qp[m] - r["q"][m]) ** 2)
        n += m.sum()
    return se / max(n, 1)


def scores(runs, prm=None, const=False):
    y, p = [], []
    for r in runs:
        m = r["t"] > T_MIN
        if const:
            qp = np.full(len(r["t"]), r["q"][m].mean())
        else:
            qp, _ = segment_run(r, prm)
        mm = m & ~np.isnan(qp)
        y.append(r["q"][mm]); p.append(qp[mm])
    y, p = np.concatenate(y), np.concatenate(p)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    r2 = float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    return r2, rmse


# ---- Forecasting (used by baselines.py) ------------------------------------------
@njit(parallel=True, cache=True)
def _forecast_many(W0, a, q0, x0, phist, Bf, prm):
    n, H = Bf.shape
    qmax = np.empty(n)
    edr = np.empty(n)
    qend = np.empty((n, H))
    for k in prange(n):
        qe, qm, _, ed = simulate(W0[k], a[k], q0[k], x0[k], phist[k], Bf[k], prm, False)
        qmax[k] = qm.max()
        edr[k] = ed.sum()
        qend[k] = qe
    return qmax, edr, qend


def forecast_inputs(df):
    """Per-row initial state from PAST data only (df sorted by run, time)."""
    W0 = np.nan_to_num(np.stack([df[f"cwnd_bytes_{i}"].values for i in range(N_FLOWS)], 1) / MSS)
    rt = np.stack([df[f"rtt_sec_{i}"].values for i in range(N_FLOWS)], 1)
    # propagation RTT per flow = smallest RTT seen in that run after warm-up
    steady = pd.DataFrame(np.where(df.time.values[:, None] >= T_MIN, rt, np.nan))
    a = steady.groupby(df.run_id.values).transform("min").values
    a = np.where(np.isnan(rt), 0.0, np.nan_to_num(a))   # flow not started yet -> inactive
    pl = pd.Series(loss_fraction(df), index=df.index)
    g = pl.groupby(df.run_id.values)
    phist = np.stack([g.shift(k).fillna(0).values for k in range(20)], 1)
    return W0, a, df.q_bytes.values.astype(float), df.x_hat.values.astype(float), phist


def fluid_forecast(df, B_future, rho, inputs=None):
    """Score each row: forecast the next H bins given a burst forecast B_future [n, H].
    Returns (score, predicted max queue, expected drops)."""
    W0, a, q0, x0, phist = inputs if inputs is not None else forecast_inputs(df)
    qmax, edr, _ = _forecast_many(W0, a, q0, x0, phist, np.ascontiguousarray(B_future, float),
                                  phys_params(rho))
    score = np.maximum(qmax / MAX_TH, 1 - np.exp(-edr)) + 1e-3 * qmax / MAX_TH
    return score, qmax, edr


# ---- Radau cross-check ----------------------------------------------------------
def radau_check(runs, prm, n_seg=20, seed=0):
    """Re-solve segments with scipy's implicit Radau solver and compare to RK4.
    Uses the non-delayed form (an ODE, which Radau can solve) for both solvers."""
    from scipy.integrate import solve_ivp
    prm_nd = prm.copy(); prm_nd[6] = 0.0
    rng = np.random.default_rng(seed)
    diffs = []
    out = np.empty(N_FLOWS + 2)
    for _ in range(n_seg):
        r = runs[rng.integers(len(runs))]
        i0 = int(rng.integers(np.searchsorted(r["t"], T_MIN), len(r["t"]) - 101))
        Bb = r["B"][i0 + 1:i0 + 101]
        qe, _, _, _ = simulate(r["W"][i0].copy(), r["a"], r["q"][i0], r["x"][i0],
                               np.zeros(1), Bb.copy(), prm_nd, False)

        def f(t, y, B):
            W = np.maximum(y[:N_FLOWS], 1.0)
            q = min(max(y[N_FLOWS], 0.0), BUF)
            p_del = np.array([red_p(y[N_FLOWS + 1], prm_nd[3], prm_nd[7])] * N_FLOWS)
            deriv(W, q, y[N_FLOWS + 1], r["a"], B, p_del, prm_nd, out)
            return out.copy()

        # B(t) jumps every 20 ms; an implicit solver must be restarted at each jump
        y = np.r_[r["W"][i0], r["q"][i0], r["x"][i0]]
        qr = np.empty(len(Bb))
        for b in range(len(Bb)):
            sol = solve_ivp(f, (b * DT_BIN, (b + 1) * DT_BIN), y, method="Radau",
                            args=(Bb[b],), rtol=1e-7, atol=1e-4)
            y = sol.y[:, -1].copy()
            y[N_FLOWS] = min(max(y[N_FLOWS], 0.0), BUF)
            qr[b] = y[N_FLOWS]
        diffs.append(np.mean(np.abs(qr - qe)))
    return float(np.mean(diffs)), float(np.max(diffs))


def measured_sawtooth(df):
    """From the cwnd traces (20 ms bins, t >= T_MIN): fraction of the window kept after
    a cut, and window growth per RTT (in packets) while growing."""
    kept, grow = [], []
    for i in range(N_FLOWS):
        c = df[f"cwnd_bytes_{i}"]
        prev = c.groupby(df.run_id).shift(1)
        rtt = df[f"rtt_sec_{i}"]
        st = (df.time >= T_MIN) & prev.notna()
        cut = st & (c < 0.9 * prev)
        kept.append((c[cut] / prev[cut]).values)
        # congestion avoidance: no cut in this bin or the last 0.5 s (bins without growth count too)
        recent_cut = cut.astype(int).groupby(df.run_id).transform(
            lambda s: s.rolling(25, min_periods=1).max()).astype(bool)
        ca = st & ~recent_cut & (c >= prev)
        grow.append(((c[ca] - prev[ca]) / MSS * rtt[ca] / DT_BIN).values)
    kept, grow = np.concatenate(kept), np.concatenate(grow)
    return dict(window_kept_after_cut_median=float(np.median(kept)),
                growth_pkts_per_rtt_mean=float(np.mean(grow)))


def pick_fit_runs(df, n=12):
    tr = sorted(df[df.split == "train"].run_id.unique())
    by_cfg = {}
    for rid in tr:
        by_cfg.setdefault(rid.split("_")[0], []).append(rid)
    picked = [v[0] for v in by_cfg.values()]           # one run per config first
    step = max(1, len(picked) // n)
    return picked[::step][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sweep_out_v2/dataset_all_runs.csv")
    ap.add_argument("--out", default="results/mgt_phys")
    ap.add_argument("--legacy-out", default="results/legacy")
    ap.add_argument("--check-radau", action="store_true")
    a = ap.parse_args()
    out, lout = Path(a.out), Path(a.legacy_out)
    out.mkdir(parents=True, exist_ok=True); lout.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.data)
    fit_ids = pick_fit_runs(df)
    test_ids = sorted(df[df.split == "test"].run_id.unique())
    runs = {rid: run_arrays(g) for rid, g in df[df.run_id.isin(fit_ids + test_ids)].groupby("run_id")}
    fit_runs = [runs[r] for r in fit_ids]
    test_runs = [runs[r] for r in test_ids]
    print(f"fitting on {len(fit_runs)} training runs, evaluating on {len(test_runs)} test runs")

    t0 = time.time()
    res = minimize_scalar(lambda rho: fit_loss(fit_runs, phys_params(rho)),
                          bounds=(0.2, 4.0), method="bounded", options={"xatol": 1e-3})
    rho = float(res.x)
    print(f"physical model: rho = {rho:.3f} (window cut per loss = {rho * (1 - CUBIC_BETA):.0%}) "
          f"[{time.time() - t0:.0f}s]")

    t0 = time.time()
    lres = minimize(lambda z: fit_loss(fit_runs, legacy_params(np.exp(z[0]), np.exp(z[1]),
                                                                np.exp(z[2]) / 1000)),
                    x0=np.log([MAXP_NS3, 1.0, 5.0]), method="Nelder-Mead",
                    options={"maxiter": 150, "xatol": 1e-2, "fatol": 1e3})
    lmaxp, lrho, ld0 = np.exp(lres.x[0]), np.exp(lres.x[1]), np.exp(lres.x[2]) / 1000
    print(f"legacy model: max_p = {lmaxp:.3f} ({lmaxp / MAXP_NS3:.1f}x ns-3), rho = {lrho:.2f}, "
          f"extra delay = {ld0 * 1000:.0f} ms [{time.time() - t0:.0f}s]")

    pp, lp = phys_params(rho), legacy_params(lmaxp, lrho, ld0)
    rows = []
    for name, kw in [("physical (1 fitted)", dict(prm=pp)), ("legacy (3 fitted)", dict(prm=lp)),
                     ("per-run constant", dict(const=True))]:
        for split, rr in [("fit", fit_runs), ("test", test_runs)]:
            r2, rmse = scores(rr, **kw)
            rows.append(dict(model=name, split=split, R2=r2, RMSE_bytes=rmse))
    fit = pd.DataFrame(rows)
    print(fit.to_string(index=False))
    fit.to_csv(out / "fit_metrics.csv", index=False)

    params = dict(rho=rho, window_cut=rho * (1 - CUBIC_BETA), alpha=ALPHA_FRIENDLY,
                  beta=CUBIC_BETA, maxp=MAXP_NS3, K_ewma=K_EWMA, fit_runs=fit_ids,
                  segment_s=SEG, dt_step=DT_STEP)
    lparams = dict(maxp=lmaxp, maxp_vs_ns3=lmaxp / MAXP_NS3, rho=lrho, extra_delay_s=ld0,
                   alpha=1.0, beta=0.5)

    if a.check_radau:
        mean_d, max_d = radau_check(test_runs, pp)
        params["radau_mean_abs_diff_bytes"] = mean_d
        params["radau_max_seg_diff_bytes"] = max_d
        print(f"RK4 vs Radau: mean |dq| = {mean_d:.1f} bytes (worst segment {max_d:.1f}) "
              f"against a {BUF:.0f}-byte buffer")

    # measured sawtooth: window kept after a cut, and growth per RTT (sanity for rho, alpha)
    saw = measured_sawtooth(df[df.split == "train"])
    params.update(saw)
    print(f"traces: window kept after a cut (median) = {saw['window_kept_after_cut_median']:.2f}"
          f" vs model 1 - rho(1-beta) = {1 - rho * (1 - CUBIC_BETA):.2f}; "
          f"growth = {saw['growth_pkts_per_rtt_mean']:.2f} pkts/RTT vs alpha = {ALPHA_FRIENDLY:.2f}")
    (out / "params.json").write_text(json.dumps(params, indent=1))
    (lout / "params.json").write_text(json.dumps(lparams, indent=1))

    # example time series for F8 (first test run)
    r = test_runs[0]
    qp, rp = segment_run(r, pp)
    ql, rl = segment_run(r, lp)
    pd.DataFrame(dict(run_id=test_ids[0], time=r["t"], q_ns3=r["q"], q_phys=qp, q_legacy=ql,
                      rate_ns3=r["rate"], rate_phys=rp, rate_legacy=rl, b_true=r["B"])
                 ).to_csv(out / "timeseries_example.csv", index=False)
    print(f"wrote {out}/params.json, fit_metrics.csv, timeseries_example.csv")


if __name__ == "__main__":
    main()
