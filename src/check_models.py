"""Verify saved model loading on a packaged sample or on regenerated features."""
from common import *
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
s=spark("snapshot-check",cores=2,shuffle=2)
# Check both null handling and threshold equality with synthetic literal rows.
sample=s.createDataFrame([(None,70.),(130.,100.),(110.,100.),(40.,None)], "PM25 double, PM10 double")
for c in POLL[2:]+["RAIN","WSPM"]:
    sample=sample.withColumn(c,F.lit(0.))
assert [r.PM10 for r in rules(sample).select("PM10").collect()]==[70.,None,100.,None]
if os.path.isdir(f"{LAKE}/gold"):
    bronze=s.read.parquet(f"{LAKE}/bronze")
    assert rules(bronze).filter("PM25 is null and PM10 is not null").count()==2506
    test=s.read.parquet(f"{LAKE}/gold").filter("split='test' and station='Dongsi' and ts >= '2016-12-15' and ts < '2016-12-22'").cache()
else:
    test=s.read.parquet(f"{RES}/dongsi_features.parquet").cache()
for model in ["LR","GBT","RF"]:
    pipeline=PipelineModel.load(f"{LAKE}/models/{model}")
    scores=pipeline.transform(test).select("station","ts",vector_to_array("probability")[1].alias("score"))
    saved=s.read.parquet(f"{LAKE}/pred/{model}_test").select("station","ts","p")
    d=scores.join(saved,["station","ts"]).agg(F.count("*"),F.max(F.abs(F.col("p")-F.col("score")))).first()
    assert d[0]==168 and d[1]<1e-9
    print(model,'loaded and verified',d[0],'scores, max difference',d[1])
s.stop()
