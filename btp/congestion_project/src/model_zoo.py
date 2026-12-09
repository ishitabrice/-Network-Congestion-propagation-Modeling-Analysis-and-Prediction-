"""
Step 5: "why XGBoost?" Train six model families on identical data, splits and scores.

    Logistic regression, random forest, XGBoost, MLP   -> the same hand-made features
    LSTM, TCN                                          -> raw last 32 bins (0.64 s) of signals

    python3 src/model_zoo.py --split run --out results/model_zoo_run
    python3 src/model_zoo.py --split cfg --out results/model_zoo_cfg
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines as BL  # noqa: E402
import burst_forecast as BF  # noqa: E402

SEQ_CHANNELS = ["q_bytes", "q_bytes_max", "x_hat", "drops", "drops_early", "flag_now",
                "cwnd_bytes_0", "cwnd_bytes_1", "cwnd_bytes_2", "rtt_sec_0", "rtt_sec_1",
                "rtt_sec_2", "b_hat_Bps", "b_true_Bps", "burst_on", "burst_age_s"]


def windows(df, L=32):
    """Row i -> indices of its own past L bins (i-L+1 .. i), never the future and never
    another run: bins before the run start repeat the run's first bin."""
    pos = np.arange(len(df))
    start = df.groupby("run_id").cumcount().values
    offs = np.arange(L - 1, -1, -1)
    back = np.minimum(offs[None, :], start[:, None])
    return pos[:, None] - back


def train_seq(net, Xs, idx, y, tr, va, epochs=30, patience=4, batch=512, lr=1e-3, seed=0):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(Xs)
    yt = torch.from_numpy(y.astype(np.float32))
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        net.train()
        order = rng.permutation(tr)
        for b in range(0, len(order), batch):
            rows = order[b:b + batch]
            xb = Xt[torch.from_numpy(idx[rows])]
            opt.zero_grad()
            loss = lossf(net(xb), yt[rows])
            loss.backward()
            opt.step()
        ap = average_precision_score(y[va], predict_seq(net, Xs, idx, va))
        if ap > best + 1e-4:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:                      # early stopping on validation AP
                break
        print(f"      epoch {ep + 1}: val AP {ap:.3f}", flush=True)
    net.load_state_dict(best_state)
    return net


def predict_seq(net, Xs, idx, rows, batch=4096):
    import torch
    net.eval()
    out = []
    Xt = torch.from_numpy(Xs)
    with torch.no_grad():
        for b in range(0, len(rows), batch):
            r = rows[b:b + batch]
            out.append(torch.sigmoid(net(Xt[torch.from_numpy(idx[r])])).numpy())
    return np.concatenate(out)


def make_nets(n_in):
    import torch.nn as nn

    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, 64, batch_first=True)
            self.head = nn.Linear(64, 1)

        def forward(self, x):
            h, _ = self.lstm(x)
            return self.head(h[:, -1]).squeeze(-1)

    class TCN(nn.Module):
        """Causal dilated 1-D convolutions (receptive field 31 bins)."""
        def __init__(self, ch=32, k=3, dil=(1, 2, 4, 8)):
            super().__init__()
            layers, c = [], n_in
            for d in dil:
                layers += [nn.ConstantPad1d(((k - 1) * d, 0), 0.0), nn.Conv1d(c, ch, k, dilation=d),
                           nn.ReLU()]
                c = ch
            self.net = nn.Sequential(*layers)
            self.head = nn.Linear(ch, 1)

        def forward(self, x):
            h = self.net(x.transpose(1, 2))
            return self.head(h[:, :, -1]).squeeze(-1)

    return LSTMNet, TCN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sweep_out_v2/dataset_all_runs.csv")
    ap.add_argument("--out", default="results/model_zoo_run")
    ap.add_argument("--split", choices=["run", "cfg"], default="run")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    H = a.horizon
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = BL.load(a.data)
    df["label"] = BL.label_for(df, H)
    if a.split == "cfg":
        df["split"] = BL.cfg_split(df)
    df["_pos"] = np.arange(len(df))
    use = (df.time >= BL.T_MIN) & df.label.notna()
    tr = np.where(use & (df.split == "train"))[0]
    va = np.where(use & (df.split == "val"))[0]
    te_df = df[use & (df.split == "test")]
    va_df = df.iloc[va]
    y = df.label.fillna(0).values.astype(int)

    bfeat, _ = BF.burst_features(df, H, BF.fit(df[df.split == "train"]))
    X = pd.concat([BL.base_features(df), BL.tcp_features(df), bfeat], axis=1).astype(float)
    med = X.iloc[tr].median()
    Xf = X.fillna(med).values                          # imputation from training rows only
    S, times = {}, {}

    def run(name, fn):
        t0 = time.time()
        S[name] = fn()
        times[name] = time.time() - t0
        print(f"  {name}: trained in {times[name]:.0f}s, val AP "
              f"{average_precision_score(y[va], S[name][va]):.3f}", flush=True)

    run("logistic_regression", lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xf[tr], y[tr])
        .predict_proba(Xf)[:, 1])
    run("random_forest", lambda: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, max_features="sqrt", n_jobs=a.threads,
        random_state=0).fit(Xf[tr], y[tr]).predict_proba(Xf)[:, 1])
    run("xgboost", lambda: BL.fit_predict(X.iloc[tr], y[tr], X.iloc[va], y[va], [X],
                                          "xgboost")[0][0])
    run("mlp", lambda: make_pipeline(
        StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                                        max_iter=100, random_state=0)).fit(Xf[tr], y[tr])
        .predict_proba(Xf)[:, 1])

    import torch
    torch.set_num_threads(a.threads)
    raw = df[SEQ_CHANNELS].astype(float)
    mu, sd = raw.iloc[tr].mean(), raw.iloc[tr].std().replace(0, 1)
    Xs = ((raw - mu) / sd).fillna(0.0).values.astype(np.float32)
    idx = windows(df, 32)
    LSTMNet, TCN = make_nets(len(SEQ_CHANNELS))
    all_rows = np.arange(len(df))
    for name, cls in [("lstm", LSTMNet), ("tcn", TCN)]:
        print(f"  training {name} ...", flush=True)
        run(name, lambda: predict_seq(train_seq(cls(), Xs, idx, y, tr, va, epochs=a.epochs),
                                      Xs, idx, all_rows))

    rows = []
    for m, s in S.items():
        thr = BL.best_threshold(va_df.label.values, s[va_df._pos.values])
        r = BL.evaluate(te_df, s, thr, H)
        r.update(model=m, train_time_s=times[m])
        rows.append(r)
    res = pd.DataFrame(rows).sort_values("AP_hard", ascending=False)
    pr = []
    for m in S:
        if m == "xgboost":
            continue
        d = BL.paired_delta(te_df, S[m], S["xgboost"], a.boot)
        d.update(model=m, vs="xgboost")
        pr.append(d)
    pr = pd.DataFrame(pr)
    res = res.merge(pr[["model", "delta", "lo", "hi", "significant"]], on="model", how="left")
    res["tie_with_xgboost"] = ~res.significant.fillna(True).astype(bool)
    res.loc[res.model == "xgboost", "tie_with_xgboost"] = False
    res = res[["model", "AP_hard", "AP_all", "AUC_hard", "onset_recall", "false_alarms_per_min",
               "train_time_s", "delta", "lo", "hi", "significant", "tie_with_xgboost"]]
    res.to_csv(out / "metrics.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
