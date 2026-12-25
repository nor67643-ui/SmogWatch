# SmogWatch
Six-hour-ahead early warning of heavy PM2.5 pollution (> 150 ug/m3) with Apache Spark, Hive tables, MLlib, Structured Streaming and MongoDB. Course project, CSCI461 Introduction to Big Data, Fall 2026.

## Run it
Needs Java 17 or 21, Python 3.10+, and about 4 GB of free memory.
```bash
pip install -r requirements.txt
docker compose up -d mongo     # or any local MongoDB on port 27017 (streaming step only)
bash run_all.sh                # about 30 minutes on 2 cores
```
| Step | Script | Lifecycle phase | Output |
|---|---|---|---|
| 1 | `src/01_ingest_audit.py` | Data preparation | bronze Parquet, Hive table `smog.observations`, `results/audit.json` |
| 2 | `src/02_prepare.py` | Data preparation | clean features and labels, `results/prepare.json` |
| 3 | `src/03_train.py` | Model planning and building | LR, RF, GBT and predictions |
| 4 | `src/04_evaluate.py` | Communicate results | persistence, onsets, episodes, bootstrap |
| 5 | `src/05_transfer_ablation.py` | Communicate results | unseen stations, feature-group ablation |
| 6 | `src/06_stream.py replay` | Operationalise | streaming scores in MongoDB, parity test |
| 7 | `src/07_scalability.py` | Operationalise | timing by data size and cores |
| 8 | `src/08_figures.py` | Communicate results | figures |

MapReduce check: `cat data/raw/*.csv | python3 mapreduce/mapper.py | sort | python3 mapreduce/reducer.py`

## What was and was not tested
Everything above was run in Spark local mode on 2 cores with MongoDB 8.0. The Kafka source (`06_stream.py kafka HOST:PORT`), HDFS paths (`SMOG_LAKE=hdfs://...`) and `docker-compose.yml` are provided for deployment but were **not** run or benchmarked.
On a cluster, the parts that read files with plain Python (`04_evaluate.py`, `08_figures.py`, the file-size audit and the replay inbox) also need a local copy of the results.

## Use it for another city
1. Put one CSV per station in `data/raw` with the columns in `docs/DATA.md`; keep a complete hourly grid (missing values as `NA`).
2. Set `THRESH`, `HORIZON`, `TRAIN_END`, `VAL_END` in `src/common.py`.
3. Retrain. Do not reuse the Beijing model.

## Licence
Code: MIT. Data: CC BY 4.0, S. Chen, doi:10.24432/C5RK5G.
