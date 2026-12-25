"""O3: train without a station, test on it. Ablation: remove feature groups. Both use the selected RF settings."""
import sys, json, numpy as np
from common import *
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.functions import vector_to_array
s = spark("transfer", shuffle=4); thr = json.load(open(f"{RES}/evaluation.json"))["thresholds"]["RF"]
g = s.read.parquet(f"{LAKE}/gold").filter("lag24 is not null and nb_d3 is not null and d6 is not null and y is not null")
emb = F.expr(f"timestamp'{TRAIN_END}' - interval {HORIZON} hours"); emv = F.expr(f"timestamp'{VAL_END}' - interval {HORIZON} hours")
tr = g.filter((F.col("split") == "train") & (F.col("ts") < emb)).select("station", "ts", "y", *FEATURES).repartition(4).cache()
va = g.filter((F.col("split") == "val") & (F.col("ts") < emv)).select("station", "ts", "y", *FEATURES).cache()
te = g.filter("split='test'").select("station", "ts", "y", "PM25", *FEATURES).cache()
def fit(d, cols): return Pipeline(stages=[VectorAssembler(inputCols=cols, outputCol="v"), RandomForestClassifier(labelCol="y", featuresCol="v", numTrees=100, maxDepth=12, minInstancesPerNode=20, subsamplingRate=0.7, featureSubsetStrategy="sqrt", maxBins=64, seed=7)]).fit(d)
def score(m, d): return m.transform(d).select("station", "y", vector_to_array("probability")[1].alias("p")).toPandas()
def f1(d, t): a = d.p >= t; tp = (a & (d.y == 1)).sum(); return float(2 * tp / (a.sum() + (d.y == 1).sum()))
def curve(d):
    o = np.argsort(-d.p.to_numpy(), kind="stable"); y = d.y.to_numpy()[o]; tp = np.cumsum(y); k = np.arange(1, len(y) + 1); P, R = tp / k, tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, R]) * P)), float(d.p.to_numpy()[o][np.argmax(2 * P * R / np.maximum(P + R, 1e-12))])
S = sorted(r[0] for r in tr.select("station").distinct().collect()); folds = [S[i::4] for i in range(4)]
res = {"folds": folds, "unseen": {}}
for h in folds:
    m = fit(tr.filter(~F.col("station").isin(h)), FEATURES); d = score(m, te.filter(F.col("station").isin(h)))
    for st in h: res["unseen"][st] = f1(d[d.station == st], thr)
    print(h, {st: res["unseen"][st] for st in h}, flush=True); save("transfer", res)
G = {"neighbours": ["nb_mean", "nb_max", "nb_d3"], "meteorology": ["TEMP","PRES","DEWP","RAIN","WSPM","wind_u","wind_v","dew_dep","pres_d6","temp_d6"],
     "co-pollutants": ["log_pm10", "SO2", "NO2", "CO", "O3"], "PM2.5 history": ["lag1","lag3","lag6","lag12","lag24","mean3","mean6","mean24","max24","d3","d6"], "calendar": ["hour_sin","hour_cos","mon_sin","mon_cos"]}
ab = {}
for k, c in G.items():
    m = fit(tr, [f for f in FEATURES if f not in c]); _, t = curve(score(m, va)); d = score(m, te); a, _ = curve(d)
    ab[k] = {"n": len(c), "test_pr_auc": a, "test_f1": f1(d, t)}; print(k, ab[k], flush=True); save("ablation", ab)
