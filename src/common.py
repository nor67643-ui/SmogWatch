"""Shared configuration, cleaning and feature logic (used by BOTH batch and streaming)."""
import json, math, os, time
os.environ["TZ"] = "UTC"; (getattr(time, "tzset", lambda: None))()   # Python and Spark must agree on the clock, or alerts shift by the local UTC offset
from pyspark.sql import SparkSession, functions as F, Window as W, types as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("SMOG_RAW", os.path.join(ROOT, "data", "raw"))
LAKE = os.environ.get("SMOG_LAKE", os.path.join(ROOT, "lake"))   # hdfs://... on a cluster
RES = os.path.join(ROOT, "results")

os.makedirs(RES, exist_ok=True); os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
THRESH, HORIZON = 150.0, 6                       # ug/m3, hours
TRAIN_END, VAL_END = "2015-03-01", "2016-03-01"  # train < TRAIN_END <= val < VAL_END <= test
LOCF_H = 6                                       # longest gap bridged by last observation
POLL = ["PM25", "PM10", "SO2", "NO2", "CO", "O3"]
MET = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
WINSOR = ["PM10", "SO2", "NO2", "CO", "O3", "WSPM"]  # never the target variable
DIRS = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"]

SCHEMA = T.StructType([T.StructField("No", T.IntegerType())] +
    [T.StructField(c, T.IntegerType()) for c in ("year", "month", "day", "hour")] +
    [T.StructField(c, T.DoubleType()) for c in ("PM25","PM10","SO2","NO2","CO","O3","TEMP","PRES","DEWP","RAIN")] +
    [T.StructField("wd", T.StringType()), T.StructField("WSPM", T.DoubleType()), T.StructField("station", T.StringType())])

FEATURES = ["log_pm25","log_pm10","SO2","NO2","CO","O3","TEMP","PRES","DEWP","RAIN","WSPM",
  "wind_u","wind_v","dew_dep","lag1","lag3","lag6","lag12","lag24","mean3","mean6","mean24","max24",
  "d3","d6","pres_d6","temp_d6","nb_mean","nb_max","nb_d3","hour_sin","hour_cos","mon_sin","mon_cos","pm25_miss"]

def spark(app, cores="*", hive=False, shuffle=8):
    b = (SparkSession.builder.master(os.environ.get("SMOG_MASTER", f"local[{cores}]")).appName(app)
         .config("spark.driver.memory", os.environ.get("SMOG_MEM", "4g"))
         .config("spark.sql.shuffle.partitions", shuffle)
         .config("spark.sql.session.timeZone", "UTC")
         .config("spark.sql.adaptive.enabled", "true")
         .config("spark.ui.enabled", "false")
         .config("spark.ui.showConsoleProgress", "false")
         .config("spark.sql.warehouse.dir", os.path.join(LAKE, "warehouse")))
    if hive:
        b = b.config("spark.hadoop.javax.jdo.option.ConnectionURL",
                     f"jdbc:derby:;databaseName={LAKE}/metastore_db;create=true").enableHiveSupport()
    s = b.getOrCreate(); s.sparkContext.setLogLevel("ERROR"); return s

def add_ts(df):
    return df.withColumn("ts", F.make_timestamp("year", "month", "day", "hour", F.lit(0), F.lit(0)))

def rules(df):
    """Domain rules: impossible values become missing instead of being trusted."""
    for c in POLL + ["WSPM", "RAIN"]:
        df = df.withColumn(c, F.when(F.col(c) >= 0, F.col(c)))
    # PM2.5 is a subset of PM10, so PM2.5 > PM10 is inconsistent (10% tolerance): distrust PM10
    return df.withColumn("PM10", F.when(F.col("PM25") > 1.1 * F.col("PM10"), F.lit(None).cast("double")).otherwise(F.col("PM10")))

def fit_params(train):
    """Everything that is *learned* in cleaning comes from the training years only."""
    q = train.approxQuantile(WINSOR, [0.999], 0.0001)
    clim = (train.groupBy("month", "hour")
            .agg(*[F.percentile_approx(c, 0.5).alias("cl_" + c) for c in POLL + MET]))
    return {c: v[0] for c, v in zip(WINSOR, q)}, clim

def impute(df, clim):
    w = W.partitionBy("station").orderBy("ts").rowsBetween(-LOCF_H, 0)
    df = df.join(F.broadcast(clim), ["month", "hour"], "left")
    df = df.withColumn("pm25_miss", F.col("PM25").isNull().cast("double"))
    for c in POLL + MET:
        df = df.withColumn(c, F.coalesce(F.last(c, ignorenulls=True).over(w), F.col("cl_" + c)))
    df = df.withColumn("wd", F.last("wd", ignorenulls=True).over(w))
    return df.drop(*["cl_" + c for c in POLL + MET])

def winsor(df, caps):
    for c, cap in caps.items():
        df = df.withColumn(c, F.when(F.col(c) > cap, F.lit(cap)).otherwise(F.col(c)))
    return df

def clean(df, caps, clim):
    """rules -> winsorise covariates -> LOCF (<=6 h) -> month x hour climatology."""
    return impute(winsor(rules(df).withColumn("pm25_obs", F.col("PM25")), caps), clim)

def features(df):
    """Causal features only: a row at hour t uses data from hours <= t."""
    w = W.partitionBy("station").orderBy("ts")
    lag = lambda c, k: F.lag(c, k).over(w)
    roll = lambda n: w.rowsBetween(-(n - 1), 0)
    # neighbours: city sum minus own value, so no self-join is needed
    h = W.partitionBy("ts")
    own_is_max = F.col("PM25") == F.col("_m1")
    df = (df.withColumn("_s", F.sum("PM25").over(h)).withColumn("_n", F.count("PM25").over(h))
            .withColumn("_top", F.slice(F.sort_array(F.collect_list("PM25").over(h), False), 1, 2))
            .withColumn("_m1", F.col("_top")[0]).withColumn("_m2", F.col("_top")[1])
            .withColumn("nb_mean", (F.col("_s") - F.col("PM25")) / F.greatest(F.col("_n") - 1, F.lit(1)))
            .withColumn("nb_max", F.when(own_is_max, F.col("_m2")).otherwise(F.col("_m1")))
            .drop("_s", "_n", "_top", "_m1", "_m2"))
    ang = F.lit(None).cast("double")
    for i, d in enumerate(DIRS):
        ang = F.when(F.col("wd") == d, F.lit(i * math.pi / 8)).otherwise(ang)
    df = df.withColumn("_a", ang)
    for k in (1, 3, 6, 12, 24): df = df.withColumn(f"lag{k}", lag("PM25", k))
    for n in (3, 6, 24): df = df.withColumn(f"mean{n}", F.avg("PM25").over(roll(n)))
    tau = 2 * math.pi
    return (df.withColumn("max24", F.max("PM25").over(roll(24)))
      .withColumn("d3", F.col("PM25") - F.col("lag3")).withColumn("d6", F.col("PM25") - F.col("lag6"))
      .withColumn("pres_d6", F.col("PRES") - lag("PRES", 6)).withColumn("temp_d6", F.col("TEMP") - lag("TEMP", 6))
      .withColumn("nb_d3", F.col("nb_mean") - lag("nb_mean", 3))
      .withColumn("wind_u", F.coalesce(-F.col("WSPM") * F.sin("_a"), F.lit(0.0)))
      .withColumn("wind_v", F.coalesce(-F.col("WSPM") * F.cos("_a"), F.lit(0.0)))
      .withColumn("dew_dep", F.col("TEMP") - F.col("DEWP"))
      .withColumn("log_pm25", F.log1p("PM25")).withColumn("log_pm10", F.log1p("PM10"))
      .withColumn("hour_sin", F.sin(tau * F.col("hour") / 24)).withColumn("hour_cos", F.cos(tau * F.col("hour") / 24))
      .withColumn("mon_sin", F.sin(tau * F.col("month") / 12)).withColumn("mon_cos", F.cos(tau * F.col("month") / 12))
      .drop("_a"))

def label(df):
    """Target: is the *observed* PM2.5 above THRESH exactly HORIZON hours later?"""
    w = W.partitionBy("station").orderBy("ts")
    fut = F.lead("pm25_obs", HORIZON).over(w)
    return df.withColumn("pm25_fut", fut).withColumn("y", F.when(fut.isNotNull(), (fut > THRESH).cast("double")))

def split_col():
    return (F.when(F.col("ts") < TRAIN_END, "train").when(F.col("ts") < VAL_END, "val").otherwise("test"))

def save(name, obj):
    os.makedirs(RES, exist_ok=True)
    json.dump(obj, open(os.path.join(RES, name + ".json"), "w"), indent=1, default=float)
