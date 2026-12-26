"""Data scale-up x cores for the cleaning + feature job; Parquet vs CSV; cache vs no cache."""
import time, sys, numpy as np, os
os.environ.pop("SMOG_MASTER", None)
from common import *
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
import json
caps = json.load(open(f"{RES}/caps.json")); res = {"scale": [], "note": "synthetic replicas of the 12 stations, timing only"}
def job(s, k):
    b = s.read.parquet(f"{LAKE}/bronze"); cl = s.read.parquet(f"{LAKE}/climatology")
    r = b.withColumn("rep", F.explode(F.sequence(F.lit(1), F.lit(k)))).withColumn("station", F.concat_ws("_", "station", "rep"))
    r = r.withColumn("ts", F.col("ts")).drop("rep")
    label(features(clean(r, caps, cl))).select("station", "ts", "y", *FEATURES).write.format("noop").mode("overwrite").save()
for cores in (1, 2):
    s = spark("scale", cores=cores, shuffle=8); job(s, 1)      # JVM warm-up, not recorded
    for k in (1, 2, 4, 8, 16):
        t = []
        for _ in range(3): a = time.time(); job(s, k); t.append(time.time() - a)
        res["scale"].append({"cores": cores, "k": k, "rows": 420768 * k, "median_s": float(np.median(t)), "all": t}); print(res["scale"][-1], flush=True)
    if cores == 2:
        def tm(f): 
            v = []
            for _ in range(5): a = time.time(); f(); v.append(time.time() - a)
            return float(np.median(v))
        q = lambda d: d.groupBy("station").agg(F.avg("PM25")).collect()
        res["csv_s"] = tm(lambda: q(s.read.csv(RAW, header=True, schema=SCHEMA, nullValue="NA"))); res["parquet_s"] = tm(lambda: q(s.read.parquet(f"{LAKE}/bronze")))
        v = VectorAssembler(inputCols=FEATURES, outputCol="v").transform(s.read.parquet(f"{LAKE}/gold").filter("split='train' and lag24 is not null and nb_d3 is not null and d6 is not null and y is not null")).select("v", "y")
        # RDD-based iteration shows the caching effect directly: 20 passes over the training vectors
        def passes(d):
            a = time.time()
            for _ in range(20): d.agg(F.avg("y"), F.count("v")).collect()
            return time.time() - a
        res["uncached_20"] = passes(v); c = v.cache(); c.count(); res["cached_20"] = passes(c); c.unpersist()
    s.stop()
save("scalability", res); print(res)
