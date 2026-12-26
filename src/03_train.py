"""Phases 3-4: model planning, training, threshold choice on validation, one test evaluation."""
import time, itertools
from common import *
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator as BCE
from pyspark.ml.functions import vector_to_array
s = spark("train", shuffle=4)
g = s.read.parquet(f"{LAKE}/gold").filter("lag24 is not null and nb_d3 is not null and d6 is not null and y is not null")
emb = lambda d: F.expr(f"timestamp'{d}' - interval {HORIZON} hours")   # purge rows whose label crosses a split
keep = ["station", "ts", "y", "PM25", "pm25_obs", "pm25_fut"]
tr = g.filter((F.col("split") == "train") & (F.col("ts") < emb(TRAIN_END))).select(*keep, *FEATURES).repartition(4).cache()
va = g.filter((F.col("split") == "val") & (F.col("ts") < emb(VAL_END))).select(*keep, *FEATURES).cache()
te = s.read.parquet(f"{LAKE}/gold").filter("split='test'").select(*keep, *FEATURES).cache()
print("rows", tr.count(), va.count(), te.count())
va_ = VectorAssembler(inputCols=FEATURES, outputCol="raw_vec")
def stages(est, scale):
    return Pipeline(stages=[va_] + ([StandardScaler(inputCol="raw_vec", outputCol="features", withMean=True)] if scale else []) + [est])
C = dict(labelCol="y")
grid = [("LR", {"regParam": r}, stages(LogisticRegression(featuresCol="features", maxIter=100, regParam=r, elasticNetParam=0.0, **C), True)) for r in (0.0, 0.001, 0.01, 0.1)]
grid += [("RF", {"maxDepth": d, "minInstancesPerNode": m, "numTrees": 100}, stages(RandomForestClassifier(featuresCol="raw_vec", numTrees=100, maxDepth=d, minInstancesPerNode=m, subsamplingRate=0.7, featureSubsetStrategy="sqrt", maxBins=64, seed=7, **C), False)) for d, m in ((8, 20), (12, 20))]
grid += [("GBT", {"maxDepth": d, "maxIter": n, "stepSize": 0.1}, stages(GBTClassifier(featuresCol="raw_vec", maxDepth=d, maxIter=n, stepSize=0.1, subsamplingRate=0.7, minInstancesPerNode=50, maxBins=64, seed=7, **C), False)) for d, n in ((4, 60), (6, 60))]
pr, roc = BCE(labelCol="y", rawPredictionCol="probability", metricName="areaUnderPR"), BCE(labelCol="y", rawPredictionCol="probability", metricName="areaUnderROC")
log, best = [], {}
for name, p, pipe in grid:
    t0 = time.time(); m = pipe.fit(tr); dt = time.time() - t0; a = pr.evaluate(m.transform(va))
    log.append({"model": name, "params": p, "val_pr_auc": a, "fit_s": dt}); print(log[-1], flush=True)
    if name not in best or a > best[name][0]: best[name] = (a, p, m, dt)
save("grid", log)
info = {}
for name, (a, p, m, dt) in best.items():
    m.write().overwrite().save(f"{LAKE}/models/{name}")
    for part, d in (("val", va), ("test", te)):
        q = m.transform(d).select(*keep, vector_to_array("probability")[1].alias("p"))
        q.coalesce(1).write.mode("overwrite").parquet(f"{LAKE}/pred/{name}_{part}")
    info[name] = {"params": p, "fit_s": dt, "val_pr_auc": a, "test_pr_auc": pr.evaluate(m.transform(te.filter("y is not null"))), "test_roc_auc": roc.evaluate(m.transform(te.filter("y is not null")))}
    fm = m.stages[-1]
    info[name]["importance"] = dict(zip(FEATURES, (fm.coefficients if name == "LR" else fm.featureImportances).toArray().tolist()))
save("models", info); print({k: {a: b for a, b in v.items() if a != "importance"} for k, v in info.items()})
