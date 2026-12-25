"""Phase 2a: raw CSV -> typed Parquet + Hive table; data-quality audit."""
import glob, os, time
from common import *
s = spark("ingest", hive=True)
t0 = time.time()
raw = s.read.csv(RAW, header=True, schema=SCHEMA, nullValue="NA")
df = add_ts(raw)
df.write.mode("overwrite").partitionBy("station").parquet(f"{LAKE}/bronze")
s.sql("CREATE DATABASE IF NOT EXISTS smog")
s.sql("DROP TABLE IF EXISTS smog.observations")
s.catalog.createTable("smog.observations", f"{LAKE}/bronze", source="parquet"); s.sql("MSCK REPAIR TABLE smog.observations")
t = s.table("smog.observations").cache(); n = t.count()
out = {"rows": n, "ingest_s": time.time() - t0, "raw_bytes": sum(map(os.path.getsize, glob.glob(RAW + "/*.csv"))),
       "parquet_bytes": sum(os.path.getsize(p) for p in glob.glob(f"{LAKE}/bronze/**/*.parquet", recursive=True)),
       "distinct_keys": t.select("station", "ts").distinct().count(),
       "null_ts": t.filter("ts is null").count()}
g = t.groupBy("station").agg(F.count("*").alias("n"), ((F.max("ts").cast("long") - F.min("ts").cast("long")) / 3600 + 1).alias("span"))
out["complete_hourly_grid"] = all(r.n == r.span for r in g.collect())
cols = POLL + MET + ["wd"]
r = t.select(*[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in cols]).first()
out["missing"] = {c: [r[c], r[c] / n] for c in cols}
out["rows_any_missing"] = t.filter(" or ".join(f"{c} is null" for c in cols)).count()
out["pm25_gt_pm10"] = t.filter("PM25 > PM10").count(); out["pm25_gt_1.1pm10"] = t.filter("PM25 > 1.1*PM10").count()
out["negative"] = t.filter(" or ".join(f"{c} < 0" for c in POLL + ["WSPM", "RAIN"])).count()
d = t.select(*POLL, *MET).summary("mean", "stddev", "min", "25%", "50%", "75%", "max").toPandas()
d.to_csv(f"{RES}/describe.csv", index=False)
# IQR audit: what would "delete outliers" throw away?
q1, q3 = t.approxQuantile("PM25", [.25, .75], 0.0); hi = q3 + 1.5 * (q3 - q1)
heavy = t.filter(f"PM25 > {THRESH}").count(); obs = t.filter("PM25 is not null").count()
out["iqr"] = {"q1": q1, "q3": q3, "fence": hi, "flagged": t.filter(f"PM25 > {hi}").count(), "heavy": heavy,
              "heavy_deleted": t.filter(f"PM25 > {max(hi, THRESH)}").count(), "observed": obs}
# gap lengths of PM2.5
w = W.partitionBy("station").orderBy("ts")
gaps = (t.withColumn("m", F.col("PM25").isNull().cast("int")).withColumn("st", ((F.col("m") == 1) & (F.coalesce(F.lag("m").over(w), F.lit(0)) == 0)).cast("int"))
        .withColumn("g", F.sum("st").over(w)).filter("m=1").groupBy("station", "g").count().toPandas()["count"])
out["gaps"] = {"n": len(gaps), "le6": int((gaps <= 6).sum()), "hours_in_le6": int(gaps[gaps <= 6].sum()), "max": int(gaps.max())}
# descriptive queries in HiveQL
s.sql("""SELECT station, COUNT(PM25) n, AVG(PM25) mean_pm25, SUM(CASE WHEN PM25>150 THEN 1 ELSE 0 END) heavy
         FROM smog.observations GROUP BY station ORDER BY station""").toPandas().to_csv(f"{RES}/station_stats.csv", index=False)
s.sql("""SELECT month, hour, AVG(PM25) pm25, AVG(CASE WHEN PM25>150 THEN 1.0 WHEN PM25 IS NOT NULL THEN 0.0 END) heavy_rate
         FROM smog.observations GROUP BY month, hour ORDER BY month, hour""").toPandas().to_csv(f"{RES}/month_hour.csv", index=False)
s.sql("""SELECT CASE WHEN ts<'2014-03-01' THEN 1 WHEN ts<'2015-03-01' THEN 2 WHEN ts<'2016-03-01' THEN 3 ELSE 4 END yr,
         AVG(PM25) pm25, AVG(CASE WHEN PM25>150 THEN 1.0 WHEN PM25 IS NOT NULL THEN 0.0 END) heavy_rate
         FROM smog.observations GROUP BY 1 ORDER BY 1""").toPandas().to_csv(f"{RES}/year_stats.csv", index=False)
t.select(*POLL, *MET).toPandas().corr().to_csv(f"{RES}/corr.csv")
save("audit", out); print(out)
