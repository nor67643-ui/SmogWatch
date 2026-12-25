"""Phase 2b: bronze -> silver (clean) -> gold (features + label)."""
import time
from common import *
s = spark("prepare"); t0 = time.time()
b = s.read.parquet(f"{LAKE}/bronze")
tr = rules(b.filter(F.col("ts") < TRAIN_END))
caps, clim = fit_params(tr)
clim.coalesce(1).write.mode("overwrite").parquet(f"{LAKE}/climatology"); save("caps", caps)
n = b.count()
capped = b.select(*[F.sum((F.col(c) > v).cast("int")).alias(c) for c, v in caps.items()]).first().asDict()
gold = label(features(clean(b, caps, clim))).withColumn("split", split_col())
gold.write.mode("overwrite").partitionBy("split").parquet(f"{LAKE}/gold")
g = s.read.parquet(f"{LAKE}/gold")
warm = g.filter("lag24 is null or nb_d3 is null or d6 is null").count()
noy = g.filter("lag24 is not null and nb_d3 is not null and d6 is not null and y is null").count()
m = g.filter("lag24 is not null and nb_d3 is not null and d6 is not null and y is not null").cache(); k = m.count()
nulls = m.filter(" or ".join(f"{c} is null or isnan({c})" for c in FEATURES)).count()
sp = {r["split"]: [r["n"], r["pos"]] for r in m.groupBy("split").agg(F.count("*").alias("n"), F.sum("y").alias("pos")).collect()}
imp = g.filter("pm25_miss=1").count()
out = {"raw": n, "dropped_warmup": warm, "dropped_no_label": noy, "model_rows": k, "reconciled": warm + noy + k == n,
       "null_features": nulls, "split": sp, "capped": capped, "pm25_imputed": imp, "seconds": time.time() - t0}
c = m.filter("split='train'").select(*FEATURES).toPandas().corr().abs()
import numpy as np
u = c.where(np.triu(np.ones(c.shape), 1).astype(bool)).stack(); out["redundant_pairs"] = [[a, b_, round(v, 3)] for (a, b_), v in u[u > .95].items()]
save("prepare", out); print(out)
