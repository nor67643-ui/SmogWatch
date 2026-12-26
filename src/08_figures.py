"""All paper figures from results/ (no numbers typed by hand)."""
import os, json, numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from common import LAKE, RES, ROOT, THRESH
mpl.rcParams.update({"font.family": "Liberation Serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999", "axes.linewidth": .7,
  "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.axisbelow": True, "xtick.color": "#444", "ytick.color": "#444", "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.8})
B, O, A, G = "#257de0", "#f47230", "#00b894", "#8a8a8a"; J = lambda n: json.load(open(f"{RES}/{n}.json"))
def out(f, n): f.savefig(f"{ROOT}/figures/{n}.pdf", bbox_inches="tight"); f.savefig(f"{ROOT}/figures/{n}.png", dpi=170, bbox_inches="tight"); plt.close(f)
ev, tr = J("evaluation"), J("transfer")
# 1 heatmap
m = pd.read_csv(f"{RES}/month_hour.csv").pivot(index="month", columns="hour", values="heavy_rate") * 100
f, a = plt.subplots(figsize=(6.4, 3)); cm = mpl.colors.LinearSegmentedColormap.from_list("b", ["#eef5fe", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
im = a.imshow(m, aspect="auto", cmap=cm, vmin=0); a.grid(False); a.set_yticks(range(12), ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]); a.set_xticks(range(0, 24, 3)); a.set_xlabel("Hour of day"); a.tick_params(length=0)
c = f.colorbar(im, pad=.02); c.outline.set_visible(False); c.set_label("Heavy-pollution hours (%)"); out(f, "heatmap")
# 2 PR curves
def pr(y, s):
    o = np.argsort(-s, kind="stable"); y, s = y[o], s[o]; tp = np.cumsum(y); k = np.arange(1, len(y) + 1); l = np.r_[s[1:] != s[:-1], True]; return (tp / y.sum())[l], (tp / k)[l]
P = {k: pd.read_parquet(f"{LAKE}/pred/{k}_test").dropna(subset=["y"]) for k in ("RF", "LR")}
f, ax = plt.subplots(1, 2, figsize=(6.6, 3), sharey=True)
for a, sub, ttl, ap in ((ax[0], False, "(a) All test hours", ev["ap"]), (ax[1], True, "(b) Eligible hours (currently $\\leq$150)", ev["ap_onset"])):
    for k, col, nm in (("RF", B, "Random forest"), ("LR", A, "Logistic regression"), ("P", G, "Persistence")):
        d = P["RF" if k == "P" else k]; d = d[d.PM25 <= THRESH] if sub else d
        r, p = pr(d.y.to_numpy(), (d.PM25 if k == "P" else d.p).to_numpy()); r, p = r[r > .01], p[-(r > .01).sum():]; a.plot(r, p, color=col, ls="--" if k == "P" else "-", label=f"{nm} ({ap['Persistence' if k == 'P' else k]:.2f})")
    a.set_title(ttl, fontsize=10, loc="left"); a.set_xlabel("Recall"); a.set_xlim(0, 1); a.set_ylim(0, 1.02); a.legend(fontsize=8, title="Avg. precision", title_fontsize=8, loc="lower left" if not sub else "upper right")
for k, mk in (("RF", "o"), ("RF (alert policy)", "D")):
    t = ev["table"][k]; ax[0].plot(t["recall"], t["precision"], mk, color=B, mec="white", ms=8); ax[0].annotate("max-F1" if k == "RF" else "alert policy", (t["recall"], t["precision"]), xytext=(6, 5), textcoords="offset points", fontsize=8)
ax[0].set_ylabel("Precision"); f.tight_layout(); out(f, "pr")
# 3 episode detection
N = [("Persistence (150)", "Persistence (150)"), ("Persistence (tuned)", "Persistence (tuned)"), ("LR", "Logistic regression"), ("GBT", "Gradient-boosted trees"), ("RF", "Random forest, max-F1"), ("RF (alert policy)", "Random forest, alert policy")]
f, a = plt.subplots(figsize=(6.2, 2.5)); v = [ev["table"][k]["ep_rate"] * 100 for k, _ in N]
a.barh(range(6), v, height=.62, color=[G, G] + [B] * 4); a.set_yticks(range(6), [n for _, n in N]); a.set_xlim(0, 100); a.grid(axis="y", visible=False); a.tick_params(length=0)
for i, (k, _) in enumerate(N): a.text(v[i] + 1.2, i, f"{v[i]:.0f}%", va="center", fontsize=9)
for i, k in ((4, "RF"), (5, "RF (alert policy)")): x = ev["chance_detection"][k] * 100; a.plot([x, x], [i - .31, i + .31], color="#111", lw=1.6, label="Chance level at the same alert rate" if i == 5 else None)
a.set_xlabel(f"Pollution episodes warned 1–6 h before onset (% of {ev['table']['RF']['ep_episodes']})"); a.legend(fontsize=8, loc="lower right"); out(f, "episodes")
# 4 transfer
S = sorted(tr["unseen"], key=lambda s: tr["seen"][s]); f, a = plt.subplots(figsize=(6.2, 3.3))
for i, s in enumerate(S): a.plot([ev["by_station"][s]["f1_pers"], max(tr["seen"][s], tr["unseen"][s])], [i, i], color="#d5d5d5", lw=1.4, zorder=1)
a.scatter([ev["by_station"][s]["f1_pers"] for s in S], range(12), s=42, color=G, marker="s", ec="white", label="Persistence", zorder=3); a.scatter([tr["seen"][s] for s in S], range(12), s=60, color=B, ec="white", label="Included", zorder=3); a.scatter([tr["unseen"][s] for s in S], range(12), s=38, color=O, marker="D", ec="white", label="Held out", zorder=4)
a.set_yticks(range(12), S); a.set_xlabel("F1 on the test year"); a.set_xlim(.55, .83); a.grid(axis="y", visible=False); a.tick_params(length=0); a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.45, 1.13), ncol=3, columnspacing=1, handletextpad=.2); out(f, "transfer")
# 5 streaming case
d = pd.read_csv(f"{RES}/stream_dongsi.csv", parse_dates=["ts"]); f, ax = plt.subplots(2, 1, figsize=(6.4, 3.6), sharex=True, height_ratios=[1.3, 1])
ax[0].plot(d.ts, d.pm25, color=B); ax[0].axhline(150, color="#444", lw=.9, ls="--"); ax[0].text(d.ts.iloc[-1], 158, "150 µg/m³", ha="right", fontsize=8); ax[0].set_ylabel("PM$_{2.5}$ now (µg/m³)"); ax[0].set_ylim(0)
ax[1].plot(d.ts, d.risk, color=O); th = ev["thresholds"]["RF_alert"]; ax[1].axhline(th, color="#444", lw=.9, ls="--"); ax[1].text(d.ts.iloc[-1], th + .04, "alert threshold", ha="right", fontsize=8); ax[1].set_ylabel("6-h-ahead risk"); ax[1].set_ylim(0, 1)
ax[1].xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b")); f.align_ylabels(); f.tight_layout(); out(f, "stream")
if os.path.exists(f"{RES}/scalability.json"):
    sc=J("scalability")
    # 6 scalability
    f, a = plt.subplots(figsize=(5.2, 2.8))
    for c, col, mk in ((1, O, "s"), (2, B, "o")):
        r = [x for x in sc["scale"] if x["cores"] == c]; X = [x["rows"] / 1e6 for x in r]; Y = [x["median_s"] for x in r]; a.plot(X, Y, color=col, marker=mk, ms=6, mec="white"); a.text(X[-1] + .12, Y[-1], f"{c} core" + "s" * (c > 1), va="center", fontsize=9)
    a.set_xlabel("Rows processed (millions)"); a.set_ylabel("Median time (s)"); a.set_ylim(0); a.set_xlim(0, 7.8); out(f, "scale")
if os.path.exists(f"{RES}/ablation.json"):
    # 7 ablation
    ab = J("ablation"); base = ev["ap"]["RF"]; k = sorted(ab, key=lambda q: base - ab[q]["test_pr_auc"]); f, a = plt.subplots(figsize=(5.6, 1.9)); v = [(base - ab[q]["test_pr_auc"]) * 100 for q in k]
    a.barh(range(len(k)), v, height=.6, color=B); a.axvline(0, color="#666", lw=.8); a.set_yticks(range(len(k)), [f"{q.capitalize() if q[0] != 'P' else q} ({ab[q]['n']})" for q in k]); a.grid(axis="y", visible=False); a.tick_params(length=0)
    for i, x in enumerate(v): a.text(x + (.04 if x >= 0 else -.04), i, f"{x:+.2f}", va="center", ha="left" if x >= 0 else "right", fontsize=8.5)
    a.set_xlim(min(v) - .4, max(v) + .4); a.set_xlabel("Loss of test PR-AUC when the group is removed (points $\\times$100)"); out(f, "ablation")
