"""Station holdouts with fold-specific cleaning, network features and calibration."""
import numpy as np
from common import *
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.functions import vector_to_array

s=spark("transfer",shuffle=6)
raw=s.read.parquet(f"{LAKE}/bronze").cache()
stations=sorted(r.station for r in raw.select("station").distinct().collect())
folds=[stations[i::4] for i in range(4)]
params=dict(numTrees=32,maxDepth=8,minInstancesPerNode=20,subsamplingRate=.7,
            featureSubsetStrategy="sqrt",maxBins=64,seed=7)
res=dict(folds=folds,params=params,unseen={},seen={},thresholds={})
def fit(d,cols):
    rf=RandomForestClassifier(labelCol="y",featuresCol="v",**params)
    return Pipeline(stages=[VectorAssembler(inputCols=cols,outputCol="v"),rf]).fit(d)
def scores(m,d):
    return m.transform(d).select("station","y",vector_to_array("probability")[1].alias("p")).toPandas()
def calibrate(d):
    a=d.sort_values("p",ascending=False)
    tp=a.y.cumsum().to_numpy()
    f=2*tp/(a.y.sum()+np.arange(1,len(a)+1))
    f[a.p.duplicated(keep="last").to_numpy()]=-1
    return float(a.p.iloc[f.argmax()])
def f1(d,t):
    a=d.p>=t
    return float(2*(a & (d.y==1)).sum()/(a.sum()+d.y.sum()))
def valid(d):
    return d.filter("lag24 is not null and nb_d3 is not null and d6 is not null and y is not null")
def subset(d,start,end):
    return d.filter((F.col("ts")>=start) & (F.col("ts")<F.expr(f"timestamp'{end}' - interval {HORIZON} hours")))
def build(d,caps,cl):
    return valid(label(features(clean(d,caps,cl)))).select("ts","station","y",*FEATURES)
for i,held in enumerate(folds+[[]]):
    if held:
        base=raw.filter(~F.col("station").isin(held))
        caps,cl=fit_params(rules(base.filter(F.col("ts")<TRAIN_END)))
        cl=cl.cache()
        # No held station contributes to median, cap, neighbour, fit or threshold.
        d=build(base.filter(F.col("ts")<VAL_END),caps,cl).cache()
        # Recompute network features on the full operating network at test time.
        te=build(raw.filter(F.col("ts")>=F.expr(f"timestamp'{VAL_END}' - interval 54 hours")),caps,cl).filter(
            (F.col("ts")>=VAL_END) & F.col("station").isin(held))
    else:
        d=valid(s.read.parquet(f"{LAKE}/gold")).select("ts","station","y",*FEATURES).cache()
        te=d.filter(F.col("ts")>=VAL_END)
    tr=subset(d,"2013-03-01",TRAIN_END)
    va=subset(d,TRAIN_END,VAL_END)
    model=fit(tr,FEATURES)
    threshold=calibrate(scores(model,va))
    pred=scores(model,te)
    res["thresholds"][str(i)]=threshold
    for st,r in pred.groupby("station"):
        res["unseen" if held else "seen"][st]=f1(r,threshold)
    print(i,threshold,res["unseen"],flush=True)
    if held:
        cl.unpersist()
        d.unpersist()
    else:
        save("transfer",res)
