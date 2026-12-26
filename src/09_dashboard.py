"""Build a self-contained explorer of the actual held-out RF forecasts."""
from common import ROOT, RES, LAKE, THRESH
import pandas as pd, json
from pathlib import Path
d=pd.read_parquet(f"{LAKE}/pred/RF_test").sort_values(["station","ts"])
v=json.load(open(f"{RES}/evaluation.json"))
data={}
for st,g in d.groupby("station"):
    assert len(g)==8760 and g.ts.min()==pd.Timestamp("2016-03-01")
    data[st]=json.loads(g[["pm25_obs","p","pm25_fut"]].to_json(orient="values",double_precision=12))
p=Path(ROOT)/"dashboard"
html=(p/"template.html").read_text().replace("__DATA__", json.dumps(data,separators=(',',':'))).replace("__CUT__",str(v['thresholds']['RF_alert'])).replace("__LIMIT__",str(THRESH))
(p/"SmogWatch.html").write_text(html)
