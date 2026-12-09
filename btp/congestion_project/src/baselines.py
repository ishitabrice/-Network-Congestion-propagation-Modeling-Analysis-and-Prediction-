"""
Step 4 (RQ2): predict "congested within the next H bins" at the end of every 20 ms bin.
Every method is trained/tuned/scored under the same rules:

  * rows with t < T_MIN (TCP start-up) are ignored
  * thresholds are chosen on validation runs; test runs are touched only for the final score
  * AP_hard = average precision on pre-breach rows (flag_now == 0): real early warning
  * paired_delta = difference of two methods on the same bootstrap-resampled test runs

    python3 src/baselines.py --split run --horizon 5 --out results/baselines_run_h5
    python3 src/baselines.py --split cfg --horizon 5 --out results/baselines_cfg_h5
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_forecast as BF  # noqa: E402
import mgt_ode  # noqa: E402

DT = 0.02
T_MIN = 3.0
MAX_TH = 15000.0
N_FLOWS = 3
SEED = 0

FAMILY = {
    "persistence": "simple rule", "rule_70pct_rising": "simple rule",
    "linear_extrap": "classical", "holt": "classical", "ar6": "classical",
    "fluid_none": "fluid model", "fluid_hold": "fluid model", "fluid_pareto": "fluid model",
    "fluid_oracle": "oracle",
    "xgboost": "machine learning", "xgb_router_only": "ML + physics",
    "xgb_burst": "ML + physics", "xgb_fluid": "ML + physics",
}
PAIRS = [("xgb_burst", "xgboost"), ("xgb_fluid", "xgboost"), ("xgb_router_only", "xgb_burst"),
         ("xgboost", "ar6"), ("fluid_hold", "fluid_none"), ("fluid_pareto", "fluid_hold"),
         ("fluid_oracle", "fluid_none"), ("fluid_oracle", "fluid_hold")]


# ---- Data, labels, splits -------------------------------------------------------
def load(path):
    df = pd.read_csv(path).sort_values(["run_id", "time"]).reset_index(drop=True)
    return df


def label_for(df, H):
    """1 if any of the next H bins is congested; NaN if the window runs off the end."""
    g = df.groupby("run_id").flag_now
    fut = sum(g.shift(-j) for j in range(1, H + 1))
    return (fut > 0).astype(float).where(fut.notna())


def cfg_split(df, n_test=4, n_val=4):
    """Hide whole burst settings: test/val configs are never seen in training."""
    cfgs = sorted(df.cfg.unique(), key=lambda c: zlib.crc32(f"cfg{c:02d}".encode()))
    test, val = set(cfgs[:n_test]), set(cfgs[n_test:n_test + n_val])
    return np.where(df.cfg.isin(test), "test", np.where(df.cfg.isin(val), "val", "train"))


# ---- Features (past only, per run) ------------------------------------------------
def base_features(df):
    g = df.groupby("run_id")
    f = pd.DataFrame(index=df.index)
    for c in ["q_bytes", "q_bytes_max", "x_hat", "drops", "drops_early", "flag_now", "dq_dt_Bps"]:
        f[c] = df[c]
    for k in range(1, 7):
        f[f"q_lag{k}"] = g.q_bytes.shift(k)
    for k in range(1, 4):
        f[f"qmax_lag{k}"] = g.q_bytes_max.shift(k)
        f[f"flag_lag{k}"] = g.flag_now.shift(k)
    f["x_hat_diff"] = df.x_hat - g.x_hat.shift(1)
    f["drops_sum5"] = g.drops.transform(lambda s: s.rolling(5, min_periods=1).sum())
    f["q_mean10"] = g.q_bytes.transform(lambda s: s.rolling(10, min_periods=1).mean())
    return f


def tcp_features(df):
    g = df.groupby("run_id")
    f = pd.DataFrame(index=df.index)
    for i in range(N_FLOWS):
        f[f"cwnd_bytes_{i}"] = df[f"cwnd_bytes_{i}"]
        f[f"rtt_sec_{i}"] = df[f"rtt_sec_{i}"]
    f["tcp_rate_Bps"] = df.tcp_rate_Bps
    f["b_hat_Bps"] = df.b_hat_Bps
    f["b_hat_lag1"] = g.b_hat_Bps.shift(1)
    f["b_hat_lag2"] = g.b_hat_Bps.shift(2)
    return f


# ---- Classical forecasters ---------------------------------------------------------
@njit(cache=True)
def _holt(q, run_start, alpha, beta, H):
    n = len(q)
    out = np.empty(n)
    lvl, tr = 0.0, 0.0
    for i in range(n):
        if run_start[i]:
            lvl, tr = q[i], 0.0
        else:
            prev = lvl
            lvl = alpha * q[i] + (1 - alpha) * (lvl + tr)
            tr = beta * (lvl - prev) + (1 - beta) * tr
        best = lvl + tr
        for h in range(2, H + 1):
            best = max(best, lvl + h * tr)
        out[i] = max(best, q[i])
    return out


def ar_fit(df, train_mask, p=6):
    g = df.groupby("run_id").q_bytes
    X = np.stack([g.shift(k).values for k in range(p)], 1)
    y = g.shift(-1).values
    m = train_mask & ~np.isnan(X).any(1) & ~np.isnan(y)
    A = np.c_[X[m], np.ones(m.sum())]
    coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return coef, X


def ar_forecast(coef, X, H):
    win = np.nan_to_num(X.copy())
    best = win[:, 0].copy()
    for _ in range(H):
        nxt = np.clip(win @ coef[:-1] + coef[-1], 0, 25000)
        best = np.maximum(best, nxt)
        win = np.c_[nxt, win[:, :-1]]
    return best


# ---- ML ----------------------------------------------------------------------------
def fit_predict(Xtr, ytr, Xva, yva, Xte_list, kind="xgboost", seed=SEED):
    """Train one model; return its scores on each X in Xte_list, the model, and train time."""
    t0 = time.time()
    if kind == "xgboost":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                              tree_method="hist", eval_metric="aucpr", n_jobs=6,
                              early_stopping_rounds=40, random_state=seed)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        preds = [m.predict_proba(X)[:, 1] for X in Xte_list]
    else:
        raise ValueError(kind)
    return preds, m, time.time() - t0


# ---- Metrics -----------------------------------------------------------------------
def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.nanargmax(f1[:-1])) if len(t) else 0
    return float(t[i]) if len(t) else 0.5


def onset_recall(ev, score, thr, H):
    """Share of congestion onsets with an alarm in at least one of the H bins before."""
    caught, total = 0, 0
    for _, g in ev.groupby("run_id", sort=False):
        f = g.flag_now.values
        s = score[g.index.values] if isinstance(score, pd.Series) else score[g["_pos"].values]
        on = np.where((f[1:] == 1) & (f[:-1] == 0))[0] + 1
        for i in on:
            if i - H < 0:
                continue
            total += 1
            caught += bool((s[i - H:i] >= thr).any())
    return caught / max(total, 1), total


def false_alarm_episodes(ev, alarm):
    """Contiguous alarm periods during which no congestion was coming (label 0 throughout)."""
    n = 0
    for _, g in ev.groupby("run_id", sort=False):
        a = alarm[g["_rel"].values]
        y = g.label.values
        ep = np.cumsum(np.r_[a[0], a[1:] & ~a[:-1]]) * a       # episode id per alarm row
        if ep.max() > 0:
            hit = np.bincount(ep, weights=y, minlength=ep.max() + 1)[1:]
            n += int((hit == 0).sum())
    return n


def evaluate(ev, scores, thr, H):
    y, hard = ev.label.values, ev.flag_now.values == 0
    s = scores[ev["_pos"].values]
    alarm = s >= thr
    minutes = len(ev) * DT / 60
    rec, n_on = onset_recall(ev, scores, thr, H)
    ev = ev.assign(_rel=np.arange(len(ev)))
    return dict(AP_all=average_precision_score(y, s),
                AP_hard=average_precision_score(y[hard], s[hard]),
                AUC_hard=roc_auc_score(y[hard], s[hard]),
                onset_recall=rec, n_onsets=n_on,
                false_alarms_per_min=false_alarm_episodes(ev, alarm) / minutes,
                precision=float((alarm & (y == 1)).sum() / max(alarm.sum(), 1)),
                threshold=thr)


def fast_ap(y, s):
    """Average precision, identical to sklearn's average_precision_score (ties handled the
    same way) but without its input-validation overhead; the bootstrap calls it ~16,000 times."""
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]   # last row of each distinct score
    tps = np.cumsum(y)[last]
    fps = (last + 1) - tps
    prec = tps / (tps + fps)
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def paired_delta(ev, sa, sb, n_boot=1000, seed=SEED):
    """AP_hard(A) - AP_hard(B) on the same bootstrap resamples of whole test runs."""
    hard = ev[ev.flag_now == 0]
    runs = [g["_pos"].values for _, g in hard.groupby("run_id")]
    labs = [g.label.values for _, g in hard.groupby("run_id")]
    rng = np.random.default_rng(seed)
    pos_all = np.concatenate(runs); y_all = np.concatenate(labs)
    point = average_precision_score(y_all, sa[pos_all]) - average_precision_score(y_all, sb[pos_all])
    d = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(len(runs), size=len(runs))
        pos = np.concatenate([runs[i] for i in pick]); y = np.concatenate([labs[i] for i in pick])
        d[b] = fast_ap(y, sa[pos]) - fast_ap(y, sb[pos])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(delta=point, lo=lo, hi=hi, significant=bool(lo > 0 or hi < 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sweep_out_v2/dataset_all_runs.csv")
    ap.add_argument("--out", default="results/baselines_run_h5")
    ap.add_argument("--split", choices=["run", "cfg"], default="run")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--mgt", default="results/mgt_phys/params.json")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    H = a.horizon
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()

    df = load(a.data)
    df["label"] = label_for(df, H)
    if a.split == "cfg":
        df["split"] = cfg_split(df)
    df["_pos"] = np.arange(len(df))
    use = (df.time >= T_MIN) & df.label.notna()
    print(f"split={a.split} horizon={H} ({H * DT * 1000:.0f} ms); runs per split: "
          f"{df.groupby('split').run_id.nunique().to_dict()}", flush=True)

    tr = (use & (df.split == "train")).values
    va_df = df[use & (df.split == "val")]
    te_df = df[use & (df.split == "test")]
    S = {}  # method -> scores for EVERY row of df

    # ---- simple rules and classical forecasting ----------------------------------
    S["persistence"] = df.flag_now.values + df.q_bytes_max.values / MAX_TH * 1e-3
    S["rule_70pct_rising"] = ((df.q_bytes >= 0.7 * MAX_TH) & (df.dq_dt_Bps > 0)).astype(float).values
    S["linear_extrap"] = (df.q_bytes + np.maximum(df.dq_dt_Bps, 0) * H * DT).values
    run_start = (df.run_id != df.run_id.shift(1)).values
    best = None
    for al in (0.2, 0.4, 0.6, 0.8):
        for be in (0.1, 0.3, 0.5):
            s = _holt(df.q_bytes.values.astype(float), run_start, al, be, H)
            v = average_precision_score(va_df.label, s[va_df._pos])
            if best is None or v > best[0]:
                best = (v, al, be, s)
    S["holt"] = best[3]
    coef, Xar = ar_fit(df, tr)
    S["ar6"] = ar_forecast(coef, Xar, H)
    print(f"  classical done (Holt alpha={best[1]}, beta={best[2]}) [{time.time() - T0:.0f}s]",
          flush=True)

    # ---- burst term and fluid model ----------------------------------------------
    bprm = BF.fit(df[df.split == "train"])
    bfeat, bfc = BF.burst_features(df, H, bprm)
    rho = json.load(open(a.mgt))["rho"]
    inputs = mgt_ode.forecast_inputs(df)
    fluid_extra = {}
    for k in ("none", "hold", "pareto", "oracle"):
        sc, qmax, edr = mgt_ode.fluid_forecast(df, bfc[k], rho, inputs)
        S[f"fluid_{k}"] = sc
        fluid_extra[k] = (qmax, edr)
    print(f"  fluid forecasts done (rho={rho:.3f}) [{time.time() - T0:.0f}s]", flush=True)

    # ---- XGBoost variants --------------------------------------------------------
    base, tcp = base_features(df), tcp_features(df)
    fl = pd.DataFrame({"fluid_hold_qmax": fluid_extra["hold"][0],
                       "fluid_hold_edrops": fluid_extra["hold"][1],
                       "fluid_hold_score": S["fluid_hold"]}, index=df.index)
    feature_sets = {
        "xgboost": [base, tcp],
        "xgb_burst": [base, tcp, bfeat],
        "xgb_fluid": [base, tcp, fl],
        "xgb_router_only": [base, bfeat],
    }
    importances, train_times = {}, {}
    va_m = (use & (df.split == "val")).values
    for name, parts in feature_sets.items():
        X = pd.concat(parts, axis=1).astype(float)
        (s,), model, secs = fit_predict(X[tr], df.label[tr], X[va_m], df.label[va_m], [X], "xgboost")
        S[name] = s
        train_times[name] = secs
        importances[name] = pd.Series(model.feature_importances_, index=X.columns)
        print(f"  {name}: {X.shape[1]} features, trained in {secs:.0f}s", flush=True)

    # ---- Score ---------------------------------------------------------------------
    rows = []
    for m, s in S.items():
        thr = best_threshold(va_df.label.values, s[va_df._pos.values])
        r = evaluate(te_df, s, thr, H)
        r.update(method=m, family=FAMILY[m], train_time_s=train_times.get(m, np.nan))
        rows.append(r)
    res = pd.DataFrame(rows).sort_values("AP_hard", ascending=False)
    cols = ["method", "family", "AP_hard", "AP_all", "AUC_hard", "onset_recall",
            "false_alarms_per_min", "precision", "threshold", "n_onsets", "train_time_s"]
    res = res[cols]
    res.to_csv(out / "metrics.csv", index=False)
    print(res.drop(columns=["threshold", "n_onsets"]).round(3).to_string(index=False), flush=True)

    pr = []
    print(f"  significance tests: {len(PAIRS)} pairs x {a.boot} bootstrap resamples ...", flush=True)
    for k, (A, B) in enumerate(PAIRS, 1):
        print(f"    [{k}/{len(PAIRS)}] {A} vs {B}", flush=True)
        d = paired_delta(te_df, S[A], S[B], a.boot)
        d.update(A=A, B=B)
        pr.append(d)
    pr = pd.DataFrame(pr)[["A", "B", "delta", "lo", "hi", "significant"]]
    pr.to_csv(out / "paired.csv", index=False)
    print(pr.round(3).to_string(index=False), flush=True)

    # AUC by burst state, pre-breach rows only (F3)
    hard = te_df[te_df.flag_now == 0]
    state = np.where(hard.burst_on == 0, "OFF",
                     np.where(hard.burst_age_s < 0.1, "burst first 100 ms", "later in burst"))
    st_rows = []
    for m in ["fluid_none", "fluid_hold", "fluid_pareto", "fluid_oracle", "xgboost", "xgb_burst"]:
        for stname in ["OFF", "burst first 100 ms", "later in burst"]:
            sel = state == stname
            y = hard.label.values[sel]
            if y.min() == y.max():
                continue
            st_rows.append(dict(method=m, state=stname, n=int(sel.sum()), pos_rate=y.mean(),
                                AUC=roc_auc_score(y, S[m][hard._pos.values[sel]])))
    pd.DataFrame(st_rows).to_csv(out / "states.csv", index=False)

    # PR curves (F4), importances (F7), test scores
    curves = []
    for m in ["persistence", "ar6", "fluid_hold", "fluid_oracle", "xgboost", "xgb_burst",
              "xgb_router_only"]:
        p, r, _ = precision_recall_curve(hard.label, S[m][hard._pos.values])
        keep = np.unique(np.linspace(0, len(p) - 1, 400).astype(int))
        curves.append(pd.DataFrame(dict(method=m, precision=p[keep], recall=r[keep])))
    pd.concat(curves).to_csv(out / "pr_curves.csv", index=False)
    pd.DataFrame(importances).to_csv(out / "feature_importance.csv")
    sc = te_df[["run_id", "time", "label", "flag_now", "burst_on", "burst_age_s"]].copy()
    for m, s in S.items():
        sc[m] = s[te_df._pos.values]
    sc.to_csv(out / "test_scores.csv.gz", index=False)
    json.dump(dict(split=a.split, horizon=H, rho=rho, burst_fit=bprm, ar_coef=list(coef),
                   holt=dict(alpha=best[1], beta=best[2]),
                   test_runs=sorted(te_df.run_id.unique())),
              open(out / "run_info.json", "w"), indent=1)
    print(f"wrote {out} [{time.time() - T0:.0f}s]")


if __name__ == "__main__":
    main()
