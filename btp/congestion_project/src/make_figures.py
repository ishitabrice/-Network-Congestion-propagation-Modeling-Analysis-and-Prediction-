"""
Step 6: every figure and table in the report is generated from the result files,
never typed by hand. Re-run an experiment, then:

    python3 src/make_figures.py          (from congestion_project/)

Output: results/figures/F1..F9 (+ unseen-setting variants) and report_tables.md
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path("results")
FIG = R / "figures"
FAMILY_COLOR = {"simple rule": "#9e9e9e", "classical": "#9e9e9e", "fluid model": "#3b6fb6",
                "oracle": "#3b6fb6", "machine learning": "#e07b22", "ML + physics": "#2e8b57"}
NICE = {"persistence": "Persistence", "rule_70pct_rising": "Rule: >70% MaxTh & rising",
        "linear_extrap": "Linear extrapolation", "holt": "Holt", "ar6": "AR(6)",
        "fluid_none": "Fluid, no burst", "fluid_hold": "Fluid, burst held",
        "fluid_pareto": "Fluid, Pareto burst forecast", "fluid_oracle": "Fluid, TRUE future burst (oracle)",
        "xgboost": "XGBoost", "xgb_router_only": "XGBoost, router-only",
        "xgb_burst": "XGBoost + burst state", "xgb_fluid": "XGBoost + fluid forecast",
        "logistic_regression": "Logistic regression", "random_forest": "Random forest",
        "mlp": "MLP", "lstm": "LSTM", "tcn": "TCN"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight"})


def nice(m):
    return NICE.get(m, m)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("  wrote", FIG / f"{name}.png")


def fig_methods(d, name, title):
    m = pd.read_csv(d / "metrics.csv").sort_values("AP_hard")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, r in enumerate(m.itertuples()):
        ax.barh(i, r.AP_hard, color=FAMILY_COLOR[r.family],
                hatch="///" if r.family == "oracle" else None,
                edgecolor="white" if r.family != "oracle" else "#1d3f73")
        ax.text(r.AP_hard + 0.005, i, f"{r.AP_hard:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(m)), [nice(x) for x in m.method])
    ax.set_xlabel("pre-breach AP (higher is better)")
    ax.set_xlim(0, min(1, m.AP_hard.max() + 0.1))
    ax.set_title(title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
               ["#9e9e9e", "#3b6fb6", "#e07b22", "#2e8b57"]]
    ax.legend(handles, ["simple / classical", "fluid model", "ML", "ML + physics"],
              loc="lower right", frameon=False, fontsize=8)
    save(fig, name)


def fig_paired(d, name, title):
    p = pd.read_csv(d / "paired.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for i, r in enumerate(p.itertuples()):
        c = "black" if r.significant else "#9e9e9e"
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=2)
        ax.plot(r.delta, i, "o", color=c)
        ax.text(max(r.hi, r.delta) + 0.005, i, f"{r.delta:+.3f}", va="center", fontsize=8, color=c)
    ax.axvline(0, color="#555", lw=0.8, ls="--")
    ax.set_yticks(range(len(p)), [f"{nice(a)}  vs  {nice(b)}" for a, b in zip(p.A, p.B)])
    ax.set_xlabel("difference in pre-breach AP (A - B), 95% bootstrap interval over test runs")
    ax.set_title(title)
    save(fig, name)


def fig_states(d, name, title):
    s = pd.read_csv(d / "states.csv")
    states = ["OFF", "burst first 100 ms", "later in burst"]
    methods = ["fluid_none", "fluid_hold", "fluid_pareto", "fluid_oracle", "xgboost", "xgb_burst"]
    colors = ["#c6d4ea", "#7fa1d3", "#3b6fb6", "#f2c94c", "#e07b22", "#2e8b57"]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    w = 0.13
    for j, (m, c) in enumerate(zip(methods, colors)):
        v = [s[(s.method == m) & (s.state == st)].AUC.mean() for st in states]
        ax.bar(np.arange(3) + (j - 2.5) * w, v, w, color=c, label=nice(m))
    ns = [int(s[s.state == st].n.max()) if (s.state == st).any() else 0 for st in states]
    ax.set_xticks(range(3), [f"{st}\n(n={n})" for st, n in zip(states, ns)])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("AUC on pre-breach rows")
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper right")
    ax.set_title(title)
    save(fig, name)


def fig_pr(d, name, title):
    c = pd.read_csv(d / "pr_curves.csv")
    col = {"persistence": "#bdbdbd", "ar6": "#757575", "fluid_hold": "#3b6fb6",
           "fluid_oracle": "#f2c94c", "xgboost": "#e07b22", "xgb_burst": "#2e8b57",
           "xgb_router_only": "#86c5a0"}
    fig, ax = plt.subplots(figsize=(5, 4))
    for m, g in c.groupby("method", sort=False):
        ax.plot(g.recall, g.precision, color=col.get(m, "k"), lw=1.6, label=nice(m),
                ls="--" if m == "fluid_oracle" else "-")
    ax.set_xlabel("recall (share of pre-breach positives caught)")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(title)
    save(fig, name)


def fig_horizon():
    hs = [(3, 60), (5, 100), (10, 200)]
    rows = []
    for h, ms in hs:
        f = R / f"baselines_run_h{h}" / "metrics.csv"
        if f.exists():
            m = pd.read_csv(f)
            m["ms"] = ms
            rows.append(m)
    if not rows:
        return
    m = pd.concat(rows)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.axvspan(48, 124, color="#eeeeee", label="TCP round-trip times (48-124 ms)")
    col = {"xgb_burst": "#2e8b57", "xgboost": "#e07b22", "xgb_router_only": "#86c5a0",
           "fluid_hold": "#3b6fb6", "ar6": "#757575", "persistence": "#bdbdbd"}
    for meth, c in col.items():
        g = m[m.method == meth].sort_values("ms")
        ax.plot(g.ms, g.AP_hard, "o-", color=c, label=nice(meth))
    ax.set_xticks([60, 100, 200])
    ax.set_xlabel("warning horizon (ms)")
    ax.set_ylabel("pre-breach AP")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("F5. How far ahead can we warn?")
    save(fig, "F5_horizon")


def fig_fit():
    f = R / "mgt_phys" / "fit_metrics.csv"
    if not f.exists():
        return
    m = pd.read_csv(f)
    m = m[m.split == "test"]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.8))
    col = ["#3b6fb6", "#e07b22", "#424242"]
    for ax, met, lab in [(axs[0], "R2", "R² on test runs (higher is better)"),
                         (axs[1], "RMSE_bytes", "RMSE (bytes, lower is better)")]:
        ax.bar(range(len(m)), m[met], color=col)
        for i, v in enumerate(m[met]):
            ax.text(i, v, f"{v:.2f}" if met == "R2" else f"{v:.0f}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_xticks(range(len(m)), [x.replace(" (", "\n(") for x in m.model], fontsize=8)
        ax.set_title(lab, fontsize=9)
    fig.suptitle("F6. Fluid model vs ns-3 queue (test runs)")
    save(fig, "F6_fluid_fit")


def fig_timeseries():
    f = R / "mgt_phys" / "timeseries_example.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    t = t[(t.time >= 8) & (t.time <= 16)]
    fig, axs = plt.subplots(3, 1, figsize=(7, 5.5), sharex=True)
    axs[0].plot(t.time, t.q_ns3 / 1000, color="#9e9e9e", lw=1.2, label="ns-3 (packet level)")
    axs[0].plot(t.time, t.q_phys / 1000, color="#3b6fb6", lw=1.2, label="physical fluid model")
    axs[0].plot(t.time, t.q_legacy / 1000, color="#e07b22", lw=1, ls="--", label="legacy fit")
    axs[0].axhline(15, color="k", lw=0.6, ls=":")
    axs[0].set_ylabel("queue (KB)")
    axs[0].legend(fontsize=7, frameon=False, ncol=3, loc="lower center",
                  bbox_to_anchor=(0.5, 1.0))
    axs[1].plot(t.time, t.rate_ns3 * 8 / 1e6, color="#9e9e9e", lw=1.2)
    axs[1].plot(t.time, t.rate_phys * 8 / 1e6, color="#3b6fb6", lw=1.2)
    axs[1].plot(t.time, t.rate_legacy * 8 / 1e6, color="#e07b22", lw=1, ls="--")
    axs[1].set_ylabel("TCP rate (Mbps)")
    axs[2].fill_between(t.time, t.b_true * 8 / 1e6, step="pre", color="#f2c94c")
    axs[2].set_ylabel("burst B(t) (Mbps)")
    axs[2].set_xlabel("time (s)")
    fig.suptitle(f"F8. Fluid model vs ns-3, run {t.run_id.iloc[0]} "
                 f"(model re-synchronised every 2 s)")
    save(fig, "F8_timeseries")


def fig_importance(d):
    f = d / "feature_importance.csv"
    if not f.exists():
        return
    imp = pd.read_csv(f, index_col=0)["xgb_burst"].dropna().sort_values().tail(20)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.barh(range(len(imp)), imp.values,
            color=["#2e8b57" if i.startswith("burst") else "#e07b22" for i in imp.index])
    ax.set_yticks(range(len(imp)), imp.index, fontsize=8)
    ax.set_xlabel("XGBoost gain importance")
    ax.set_title("F7. What XGBoost + burst state relies on (green = burst features)")
    save(fig, "F7_importance")


def fig_models():
    a, b = R / "model_zoo_run" / "metrics.csv", R / "model_zoo_cfg" / "metrics.csv"
    if not a.exists():
        return
    ma = pd.read_csv(a)
    mb = pd.read_csv(b) if b.exists() else None
    order = ma.sort_values("AP_hard").model.tolist()
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    for i, m in enumerate(order):
        r = ma[ma.model == m].iloc[0]
        axs[0].plot(r.AP_hard, i, "o", color="#3b6fb6")
        lab = nice(m) + (" (tie)" if r.tie_with_xgboost else "")
        if mb is not None and (mb.model == m).any():
            rb = mb[mb.model == m].iloc[0]
            axs[0].plot(rb.AP_hard, i, "D", color="#e07b22")
        axs[1].barh(i, r.train_time_s, color="#9e9e9e")
        axs[0].text(0.0, i, "", fontsize=7)
        order[i] = lab
    axs[0].set_yticks(range(len(order)), order, fontsize=8)
    axs[0].set_xlabel("pre-breach AP")
    axs[0].legend(["normal test runs", "unseen burst settings"], fontsize=7, frameon=False,
                  loc="lower right")
    axs[1].set_xscale("log")
    axs[1].set_yticks([])
    axs[1].set_xlabel("training time (s, log scale)")
    fig.suptitle("F9. Six model families, identical data and scoring")
    save(fig, "F9_models")


def md_table(df, floatfmt=3):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def report_tables():
    parts = ["# Report tables (generated by make_figures.py, do not edit by hand)\n"]
    audit = R / "audit_report.txt"
    if audit.exists():
        parts += ["## Dataset audit\n", "```", audit.read_text().strip(), "```\n"]
    for title, f in [("Fluid model fit (RQ1)", R / "mgt_phys" / "fit_metrics.csv")]:
        if f.exists():
            parts += [f"## {title}\n", md_table(pd.read_csv(f)), ""]
    pj = R / "mgt_phys" / "params.json"
    if pj.exists():
        parts += ["Physical model parameters: `" + pj.read_text().replace("\n", " ") + "`\n"]
    lj = R / "legacy" / "params.json"
    if lj.exists():
        parts += ["Legacy (3 free numbers) parameters: `" + lj.read_text().replace("\n", " ") + "`\n"]
    for d in sorted(R.glob("baselines_*")):
        if (d / "metrics.csv").exists():
            m = pd.read_csv(d / "metrics.csv").drop(columns=["threshold"])
            m["method"] = m.method.map(nice)
            parts += [f"## Prediction results: {d.name}\n", md_table(m), ""]
        if (d / "paired.csv").exists():
            p = pd.read_csv(d / "paired.csv")
            p["A"], p["B"] = p.A.map(nice), p.B.map(nice)
            parts += [f"### Paired differences in pre-breach AP: {d.name}\n", md_table(p), ""]
    for d in sorted(R.glob("model_zoo_*")):
        if (d / "metrics.csv").exists():
            m = pd.read_csv(d / "metrics.csv")
            m["model"] = m.model.map(nice)
            parts += [f"## Model comparison: {d.name}\n", md_table(m), ""]
    b = R / "burst" / "forecast_accuracy.csv"
    if b.exists():
        parts += ["## Burst forecast accuracy (mean B over the horizon, test runs)\n",
                  md_table(pd.read_csv(b), 0), ""]
    (FIG / "report_tables.md").write_text("\n".join(parts))
    print("  wrote", FIG / "report_tables.md")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for split, tag, label in [("run", "", "normal test runs"), ("cfg", "_unseen", "unseen burst settings")]:
        d = R / f"baselines_{split}_h5"
        if not (d / "metrics.csv").exists():
            continue
        fig_methods(d, f"F1_methods{tag}", f"F1. Early-warning quality, 100 ms ahead ({label})")
        fig_paired(d, f"F2_paired{tag}", f"F2. Which differences are real? ({label})")
        fig_states(d, f"F3_states{tag}", f"F3. AUC by burst state ({label})")
        fig_pr(d, f"F4_pr{tag}", f"F4. Precision-recall, pre-breach rows ({label})")
    fig_horizon()
    fig_fit()
    fig_importance(R / "baselines_run_h5")
    fig_timeseries()
    fig_models()
    report_tables()


if __name__ == "__main__":
    main()
