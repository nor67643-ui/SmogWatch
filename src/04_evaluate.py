"""Phase 5: operating points, onset / episode analysis, weekly block bootstrap (reads saved predictions)."""
import json, numpy as np, pandas as pd
from common import LAKE, RES, THRESH, HORIZON, save
rng = np.random.default_rng(7)
L = {(m, p): pd.read_parquet(f"{LAKE}/pred/{m}_{p}").sort_values(["station", "ts"]).reset_index(drop=True) for m in ("LR", "RF", "GBT") for p in ("val", "test")}
def prf(y, a):
    tp, fp, fn, tn = (int(((a == i) & (y == j)).sum()) for i, j in ((1, 1), (1, 0), (0, 1), (0, 0)))
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-12), far=fp / max(fp + tn, 1), tp=tp, fp=fp, fn=fn, tn=tn)
def curve(y, s):
    o = np.argsort(-s, kind="stable"); y, s = y[o], s[o]; tp = np.cumsum(y); k = np.arange(1, len(y) + 1)
    last = np.r_[s[1:] != s[:-1], True]
    return s[last], (tp / k)[last], (tp / y.sum())[last]
def ap(y, s): _, P, R = curve(y, s); return float(np.sum(np.diff(np.r_[0, R]) * P))
def t_f1(y, s): t, P, R = curve(y, s); return float(t[np.argmax(2 * P * R / np.maximum(P + R, 1e-12))])
def t_recall(y, s, r): t, P, R = curve(y, s); return float(t[np.argmax(R >= r)])
def table(y, x, a):
    d = prf(y, a); on = x <= THRESH
    d["onset_recall"] = float(a[on & (y == 1)].mean()); d["onset_precision"] = float(y[on & (a == 1)].mean()) if (on & (a == 1)).any() else None
    d["onset_n"] = int((on & (y == 1)).sum()); return d
# Hourly forecasts and episodes have different eligibility rules.
full = {m: L[m,"test"] for m in ("LR","RF","GBT")}
grid = full["RF"]
assert not grid.duplicated(["station","ts"]).any()
assert grid.groupby("station").ts.diff().dropna().eq(pd.Timedelta(hours=1)).all()
observed = grid.y.notna().to_numpy()
for m, frame in full.items():
    assert frame[["station","ts","y"]].equals(grid[["station","ts","y"]])
    L[m,"test"] = frame.loc[observed].reset_index(drop=True)
windows = []
for station, frame in grid.groupby("station"):
    obs = frame.pm25_obs.to_numpy()
    blocks = np.lib.stride_tricks.sliding_window_view(obs, 9)
    starts = np.flatnonzero((blocks[:,:6] <= THRESH).all(1) & (blocks[:,6:] > THRESH).all(1))
    windows.extend(frame.index.to_numpy()[starts])
idx = np.array(windows)[:,None] + np.arange(6)
def episodes(a):
    flags = a[idx] == 1
    hit = flags.any(1)
    lead = 6 - flags[hit].argmax(1)
    return dict(episodes=len(hit), detected=int(hit.sum()), rate=float(hit.mean()),
                median_lead_h=float(np.median(lead)) if len(lead) else None,
                mean_lead_h=float(np.mean(lead)) if len(lead) else None)
v0, t0 = L["RF", "val"], L["RF", "test"]; y, x = t0.y.to_numpy(), t0.PM25.to_numpy(); out = {}
rows = {"Persistence (150)": (x > THRESH).astype(int)}
tp = t_f1(v0.y.to_numpy(), v0.PM25.to_numpy()); rows["Persistence (tuned)"] = (x >= tp).astype(int)
thr = {"persistence_tuned": tp}
for m in ("LR", "RF", "GBT"):
    assert (L[m, "test"].ts.values == t0.ts.values).all()
    thr[m] = t_f1(L[m, "val"].y.to_numpy(), L[m, "val"].p.to_numpy()); rows[m] = (L[m, "test"].p.to_numpy() >= thr[m]).astype(int)
# alert policy: the validation threshold with >= 0.85 recall (0.05 safety margin over the 0.80 target)
thr["RF_alert"] = t_recall(v0.y.to_numpy(), v0.p.to_numpy(), 0.85); rows["RF (alert policy)"] = (t0.p.to_numpy() >= thr["RF_alert"]).astype(int)
all_alerts = {"Persistence (150)": (grid.PM25.to_numpy()>THRESH), "Persistence (tuned)": (grid.PM25.to_numpy()>=tp)}
for m in full:
    all_alerts[m] = full[m].p.to_numpy() >= thr[m]
all_alerts["RF (alert policy)"] = grid.p.to_numpy() >= thr["RF_alert"]
out["counts"] = {"issued":len(grid), "hourly_scored":len(y), "episodes":len(idx)}
flags=all_alerts["RF (alert policy)"][idx]
events=grid.loc[idx[:,0]+6,["station","ts"]].copy()
events["lead_hours"]=np.where(flags.any(1),6-flags.argmax(1),0)
events.to_csv(f"{RES}/episodes.csv",index=False)
out["table"] = {k: {**table(y, x, a), **{"ep_" + q: w for q, w in episodes(all_alerts[k]).items()}} for k, a in rows.items()}
out["thresholds"] = thr; out["base_rate"] = float(y.mean())
out["ap"] = {"Persistence": ap(y, x), **{m: ap(L[m, "test"].y.to_numpy(), L[m, "test"].p.to_numpy()) for m in ("LR", "RF", "GBT")}}
on = x <= THRESH
out["ap_onset"] = {"base": float(y[on].mean()), "Persistence": ap(y[on], x[on]), **{m: ap(y[on], L[m, "test"].p.to_numpy()[on]) for m in ("LR", "RF", "GBT")}}
# chance level: shift each alert series by 3-49 whole weeks, keeping its rate and burstiness
def shifted(a, k): return pd.Series(a).groupby(grid.station.to_numpy()).transform(lambda q: np.roll(q.to_numpy(), k * 168)).to_numpy()
out["chance_detection"] = {k: float(np.mean([episodes(shifted(all_alerts[k], w))["rate"] for w in range(3, 50, 2)])) for k in ("RF", "RF (alert policy)")}
wk = ((t0.ts - t0.ts.min()).dt.days // 7).to_numpy(); W = wk.max() + 1
def cnt(a): return np.stack([np.bincount(wk, w, W) for w in ((a == 1) & (y == 1), (a == 1) & (y == 0), (a == 0) & (y == 1))])
f = lambda c: 2 * c[0] / (2 * c[0] + c[1] + c[2])
c = {k: cnt(a) for k, a in rows.items()}; ix = rng.integers(0, W, (5000, W)); out["bootstrap"] = {"weeks": int(W)}
for a, b in (("RF", "Persistence (150)"), ("RF", "Persistence (tuned)"), ("RF", "LR"), ("RF", "GBT")):
    d = [f(c[a][:, i].sum(1)) / f(c[b][:, i].sum(1)) - 1 for i in ix]
    out["bootstrap"][f"{a} vs {b}"] = {"rel_gain": f(c[a].sum(1)) / f(c[b].sum(1)) - 1, "ci": [float(q) for q in np.percentile(d, [2.5, 97.5])]}
p = t0.p.to_numpy(); q = np.minimum((p * 10).astype(int), 9)
out["calibration"] = [[float(p[q == i].mean()), float(y[q == i].mean()), int((q == i).sum())] for i in range(10) if (q == i).any()]; out["brier"] = float(((p - y) ** 2).mean())
mon = t0.ts.dt.month
out["by_month"] = {int(k): {"base": float(y[mon == k].mean()), "f1": prf(y[mon == k], rows["RF"][mon == k])["f1"], "f1_pers": prf(y[mon == k], rows["Persistence (150)"][mon == k])["f1"]} for k in range(1, 13)}
out["by_station"] = {st: {**prf(y[t0.station == st], rows["RF"][t0.station == st]), "f1_pers": prf(y[t0.station == st], rows["Persistence (150)"][t0.station == st])["f1"]} for st in sorted(t0.station.unique())}
save("evaluation", out)
for k, v in out["table"].items(): print(k, {a: round(b, 3) if b is not None else b for a, b in v.items()})
for k in ("thresholds", "ap", "ap_onset", "bootstrap", "calibration", "brier", "chance_detection"): print(k, out[k])
