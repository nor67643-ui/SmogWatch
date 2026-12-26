"""Phase 6: Structured Streaming scoring. Hourly messages -> foreachBatch -> MongoDB (readings, alerts).
usage: 06_stream.py replay            file source (used for the results in the paper)
       06_stream.py kafka HOST:PORT   Kafka topic 'air-quality' (needs --packages spark-sql-kafka-0-10; not benchmarked)"""
import sys, os, json, time, shutil, random
from datetime import datetime, timedelta, timezone
from pymongo import MongoClient, UpdateOne
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from common import *
START, END, HIST_H = datetime(2016, 12, 15), datetime(2016, 12, 22), 54
mode = sys.argv[1] if len(sys.argv) > 1 else "replay"
s = spark("stream", shuffle=2)
s.conf.set("spark.sql.adaptive.enabled", "false")
db = MongoClient(os.environ.get("MONGO_URI", "mongodb://127.0.0.1:27017"), tz_aware=False)["smogwatch_replay" if mode == "replay" else "smogwatch_live"]
model = PipelineModel.load(f"{LAKE}/models/RF"); caps = json.load(open(f"{RES}/caps.json"))
clim = s.read.parquet(f"{LAKE}/climatology").cache(); clim.count()
TH = json.load(open(f"{RES}/evaluation.json"))["thresholds"]["RF_alert"]
MSG = T.StructType([f for f in SCHEMA if f.name != "No"]); cols = MSG.fieldNames()
def key(r): return f"{r['station']}|{r['year']:04d}{r['month']:02d}{r['day']:02d}{r['hour']:02d}"
def upsert(rows):
    ops = [UpdateOne({"_id": key(r)}, {"$set": {**r, "ts": datetime(r["year"], r["month"], r["day"], r["hour"])}}, upsert=True) for r in rows]
    return db.readings.bulk_write(ops, ordered=False) if ops else None
def score(batch, bid):
    t0 = time.time(); rows = [r.asDict() for r in batch.collect()]
    if not rows: return
    upsert(rows)                                              # _id = station|hour: replays and duplicates are harmless
    hrs = sorted({datetime(r["year"], r["month"], r["day"], r["hour"]) for r in rows})
    hist = list(db.readings.find({"ts": {"$gte": hrs[0] - timedelta(hours=HIST_H), "$lte": hrs[-1]}}, {c: 1 for c in cols} | {"_id": 0}))
    d = s.createDataFrame([tuple(h.get(c) for c in cols) for h in hist], MSG)
    x = features(clean(add_ts(d), caps, clim))               # the SAME functions as the batch layer
    x = x.filter(F.col("ts").isin(hrs) & F.col("lag24").isNotNull() & F.col("nb_d3").isNotNull() & F.col("d6").isNotNull())
    out = model.transform(x).select("station", "ts", "PM25", vector_to_array("probability")[1].alias("p")).collect()
    ops = [UpdateOne({"_id": f"{r.station}|{r.ts:%Y%m%d%H}"}, {"$set": {"station": r.station, "issued_for": r.ts + timedelta(hours=HORIZON), "ts": r.ts,
            "pm25_now": r.PM25, "risk": r.p, "alert": bool(r.p >= TH), "batch": bid}}, upsert=True) for r in out]
    if ops: db.alerts.bulk_write(ops, ordered=False)
    db.metrics.insert_one({"batch": bid, "seconds": time.time() - t0, "messages": len(rows), "scored": len(out)})
if mode == "kafka":
    src = (s.readStream.format("kafka").option("kafka.bootstrap.servers", sys.argv[2]).option("subscribe", "air-quality").load()
           .select(F.from_json(F.col("value").cast("string"), MSG).alias("m")).select("m.*"))
    src.writeStream.foreachBatch(score).option("checkpointLocation", f"{LAKE}/ckpt_kafka").trigger(processingTime="10 seconds").start().awaitTermination()
else:
    if db.list_collection_names(): raise RuntimeError("Use an empty smogwatch_replay database or archive the previous run first.")
    db.readings.create_index("ts"); db.alerts.create_index([("station", 1), ("ts", -1)])
    b = s.read.parquet(f"{LAKE}/bronze").select(*cols, "ts")
    upsert([{k: r[k] for k in cols} for r in b.filter((F.col("ts") >= START - timedelta(hours=HIST_H)) & (F.col("ts") < START)).collect()])
    rng = random.Random(7); inbox, late, ndup, nlate, n = f"{LAKE}/inbox", [], 0, 0, 0
    shutil.rmtree(inbox, ignore_errors=True); shutil.rmtree(f"{LAKE}/ckpt", ignore_errors=True); os.makedirs(inbox)
    by = {}
    for r in b.filter((F.col("ts") >= START) & (F.col("ts") < END)).collect(): by.setdefault(r.ts, []).append({k: r[k] for k in cols})
    T0 = time.time() - 10000
    for i, h in enumerate(sorted(by)):                        # one file = one network-hour; 3% of messages 1 h late, 5% duplicated
        msgs, nxt = list(late), []
        for m in by[h]:
            n += 1
            if rng.random() < .03 and i < len(by) - 1: nxt.append(m); nlate += 1
            else:
                msgs.append(m)
                if rng.random() < .05: msgs.append(m); ndup += 1
        late = nxt; p = f"{inbox}/h{i:04d}.json"; open(p, "w").write("\n".join(json.dumps(m) for m in msgs)); os.utime(p, (T0 + i, T0 + i))
    t0 = time.time()
    q = (s.readStream.schema(MSG).option("maxFilesPerTrigger", 1).json(inbox).writeStream.foreachBatch(score)
         .option("checkpointLocation", f"{LAKE}/ckpt").trigger(availableNow=True).start()); q.awaitTermination(); wall = time.time() - t0
    import numpy as np
    sec = np.array([m["seconds"] for m in db.metrics.find().sort("batch", 1)]); al = {a["_id"]: a for a in db.alerts.find()}
    g = s.read.parquet(f"{LAKE}/gold").filter((F.col("ts") >= START) & (F.col("ts") < END))
    ref = model.transform(g).select("station", "ts", "y", "PM25", vector_to_array("probability")[1].alias("p")).collect()
    diff = [abs(al[f"{r.station}|{r.ts:%Y%m%d%H}"]["risk"] - r.p) for r in ref]
    pairs = [(al[f"{r.station}|{r.ts:%Y%m%d%H}"]["alert"], r.y) for r in ref if r.y is not None]
    tp = sum(a and y == 1 for a, y in pairs); fp = sum(a and y == 0 for a, y in pairs); fn = sum((not a) and y == 1 for a, y in pairs)
    out = {"batches": len(sec), "messages_unique": n, "duplicates": ndup, "late": nlate, "readings_in_db": db.readings.count_documents({"ts": {"$gte": START}}), "alerts_docs": len(al),
           "p50": float(np.median(sec)), "p95": float(np.percentile(sec, 95)), "max": float(sec.max()), "first": float(sec[0]), "wall_s": wall,
           "parity_max_abs_diff": max(diff), "parity_exact": sum(d < 1e-9 for d in diff), "parity_n": len(diff), "tp": tp, "fp": fp, "fn": fn}
    save("stream", out); save("stream_latency", sec.tolist()); print(out)
    import csv
    with open(f"{RES}/stream_dongsi.csv", "w") as fh:
        w = csv.writer(fh); w.writerow(["ts", "pm25", "risk", "alert"])
        for a in db.alerts.find({"station": "Dongsi"}).sort("ts", 1): w.writerow([a["ts"], a["pm25_now"], a["risk"], int(a["alert"])])
    print(list(db.alerts.aggregate([{"$match": {"alert": True}}, {"$group": {"_id": "$station", "n": {"$sum": 1}}}, {"$sort": {"n": -1}}]))[:3])
