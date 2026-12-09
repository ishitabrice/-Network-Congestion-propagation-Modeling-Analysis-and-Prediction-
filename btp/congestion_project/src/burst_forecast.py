"""
Step 4b: the burst term B(t). Fit the UDP fire hose's ON/OFF durations to a Pareto
law on training runs, and forecast B over the next H bins for every row.

Burst forecasts (each an [n_rows, H] array of bytes/s), all built from the past only
except the oracle:
    none    B = 0                                   (plain MGT, no fire hose)
    hold    B = current ON rate if ON now, else 0   (persistence)
    pareto  B = rate * P(ON at t+s | state, age)    (heavy-tailed survival)
    oracle  B = the TRUE future B(t)                (cheat, measures potential only)

    python3 src/burst_forecast.py --data data/sweep_out_v2/dataset_all_runs.csv --out results/burst
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.02


def pareto_mle(d):
    d = np.asarray(d, float)
    d = d[d > 0]
    xm = d.min()
    k = len(d) / np.sum(np.log(d / xm)) if len(d) > 1 else 1.5
    return dict(xm=float(xm), k=float(max(k, 1.01)), n=int(len(d)), mean=float(d.mean()))


def periods(df):
    """Completed ON and OFF periods: run_id, kind, duration (s), and known_time = the
    first bin end at which the period is known to be over (so it can be used causally)."""
    rows = []
    for rid, g in df.groupby("run_id"):
        s = g.burst_on.values
        age = g.burst_age_s.values
        t = g.time.values
        ends = np.where(s[:-1] != s[1:])[0]            # last bin of a period
        for e in ends:
            if t[e] < 2.0 + DT:                         # before the burst source starts
                continue
            rows.append((rid, "on" if s[e] == 1 else "off", age[e] + DT / 2, t[e + 1]))
    return pd.DataFrame(rows, columns=["run_id", "kind", "dur", "known_time"])


def fit(train_df, prior_n=3.0):
    """Shape k: median per-config MLE on training runs (a router cannot learn a tail
    exponent from a handful of periods). Scale: learned online per run (see forecasts)."""
    per = periods(train_df).merge(train_df.groupby("run_id").cfg.first(), on="run_id")
    out = {}
    for kind in ("on", "off"):
        d = per[per.kind == kind]
        ks = [pareto_mle(g.dur)["k"] for _, g in d.groupby("cfg") if len(g) > 5]
        out[kind] = dict(k=float(np.median(ks)), mean_prior=float(d.dur.mean()),
                         prior_n=prior_n, n=int(len(d)), pooled=pareto_mle(d.dur))
    ok = (train_df.burst_on == 1) & (train_df.groupby("run_id").burst_on.shift(1) == 1)
    out["rate_on"] = float(train_df.loc[ok, "b_true_Bps"].mean())
    return out


def online_scale(df, per, kind, prm):
    """Per-row Pareto scale x_m from this run's own completed periods so far,
    shrunk towards the training mean: mean = x_m k / (k - 1)."""
    k, m0, n0 = prm[kind]["k"], prm[kind]["mean_prior"], prm[kind]["prior_n"]
    xm = np.empty(len(df))
    d = per[per.kind == kind]
    groups = dict(tuple(d.groupby("run_id")))
    for rid, idx in df.groupby("run_id").indices.items():
        t = df.time.values[idx]
        if rid in groups:
            g = groups[rid].sort_values("known_time")
            n = np.searchsorted(g.known_time.values, t, side="right")
            cs = np.r_[0.0, np.cumsum(g.dur.values)][n]
        else:
            n, cs = np.zeros(len(t)), np.zeros(len(t))
        mean = (cs + n0 * m0) / (n + n0)
        xm[idx] = mean * (k - 1) / k
    return xm


def survival(age, s, xm, k):
    """P(duration > age + s | duration > age) for Pareto(xm, k)."""
    a = np.maximum(age, xm)
    return (a / np.maximum(age + s, xm)) ** k


def rate_estimate(df, default):
    """Running mean ON rate per run (past and current bin only)."""
    full_on = (df.burst_on == 1) & (df.groupby("run_id").burst_on.shift(1) == 1)
    v = df.b_true_Bps.where(full_on)
    g = v.groupby(df.run_id)
    est = g.cumsum() / full_on.astype(int).groupby(df.run_id).cumsum().replace(0, np.nan)
    return est.groupby(df.run_id).ffill().fillna(default).values


def forecasts(df, H, prm):
    """Return dict of [n, H] burst forecasts. df must be sorted by run_id, time."""
    n = len(df)
    s = (np.arange(H) + 0.5) * DT                       # bin mid-points ahead
    on = df.burst_on.values.astype(bool)[:, None]
    age = df.burst_age_s.values[:, None]
    rate = rate_estimate(df, prm["rate_on"])[:, None]
    per = periods(df)
    xm_on = online_scale(df, per, "on", prm)[:, None]
    xm_off = online_scale(df, per, "off", prm)[:, None]
    p_stay_on = survival(age, s[None, :], xm_on, prm["on"]["k"])
    p_turn_on = 1 - survival(age, s[None, :], xm_off, prm["off"]["k"])
    p_on = np.where(on, p_stay_on, p_turn_on)
    g = df.groupby("run_id").b_true_Bps
    oracle = np.stack([g.shift(-(j + 1)).values for j in range(H)], 1)
    oracle = np.where(np.isnan(oracle), 0.0, oracle)
    return dict(none=np.zeros((n, H)),
                hold=np.repeat(np.where(on, rate, 0.0), H, axis=1),
                pareto=rate * p_on,
                oracle=oracle,
                p_on=p_on, rate=rate[:, 0])


def burst_features(df, H, prm):
    """Router-measurable burst-state features for the ML models."""
    f = forecasts(df, H, prm)
    return pd.DataFrame({
        "burst_on": df.burst_on.values,
        "burst_age_s": df.burst_age_s.values,
        "burst_rate_Bps": df.b_true_Bps.values,
        "burst_rate_est": f["rate"],
        "burst_p_on_mean": f["p_on"].mean(1),
        "burst_pareto_mean_Bps": f["pareto"].mean(1),
    }, index=df.index), f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sweep_out_v2/dataset_all_runs.csv")
    ap.add_argument("--out", default="results/burst")
    ap.add_argument("--horizon", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.data).sort_values(["run_id", "time"]).reset_index(drop=True)
    prm = fit(df[df.split == "train"])
    for kind in ("on", "off"):
        p = prm[kind]
        print(f"{kind.upper():3s} durations: shape k={p['k']:.2f} (median of per-config fits), "
              f"mean {p['mean_prior']:.2f}s over {p['n']} periods; "
              f"scale learned online per run")
    print(f"mean ON rate {prm['rate_on'] * 8 / 1e6:.2f} Mbps")

    # Per-config check: fitted vs configured shape
    rows = []
    for (mon, moff, sh), g in df[df.split == "train"].groupby(
            ["paretoMeanOn", "paretoMeanOff", "paretoShape"]):
        per = periods(g)
        on, off = per[per.kind == "on"].dur, per[per.kind == "off"].dur
        rows.append(dict(meanOn=mon, meanOff=moff, shape=sh, fit_k_on=pareto_mle(on)["k"],
                         fit_mean_on=on.mean(), fit_k_off=pareto_mle(off)["k"],
                         fit_mean_off=off.mean()))
    per_cfg = pd.DataFrame(rows)
    print(per_cfg.round(2).to_string(index=False))

    # How well does each burst forecast predict the mean B over the horizon?
    te = df[(df.split == "test") & (df.time >= 3.0)]
    f = forecasts(df, a.horizon, prm)
    idx = te.index.values
    truth = f["oracle"][idx].mean(1)
    acc = []
    for k in ("none", "hold", "pareto"):
        pred = f[k][idx].mean(1)
        acc.append(dict(forecast=k, MAE_Bps=np.abs(pred - truth).mean(),
                        MAE_at_burst_end=np.abs(pred - truth)[(te.burst_on.values == 1) &
                                                              (truth < f["rate"][idx] * 0.99)].mean()))
    acc = pd.DataFrame(acc)
    print(acc.round(0).to_string(index=False))
    (out / "pareto_fit.json").write_text(json.dumps(prm, indent=1))
    per_cfg.to_csv(out / "per_config_fit.csv", index=False)
    acc.to_csv(out / "forecast_accuracy.csv", index=False)


if __name__ == "__main__":
    main()
