# SmogWatch | CSCI461, Nile University

Six-hour forecasts of heavy PM2.5 at 12 Beijing stations. [Revised paper](paper/SmogWatch_Revised.pdf) · [Offline dashboard](dashboard/SmogWatch.html) · [Revision notes](docs/REVISION.md) · [Original submission](https://github.com/nor67643-ui/SmogWatch/tree/08e7fdf309b8d3587427f79f450ae52908c64598)

## Open without installing anything

- Read paper/SmogWatch_Revised.pdf. The paper directory includes its IEEEtran source, metrics and figures for Overleaf. Choose SmogWatch_Revised.tex as the main file and pdfLaTeX as the compiler.
- Open dashboard/SmogWatch.html in a browser. Choose one of the 12 stations, a historical date and an issue hour. A dash indicates a missing measurement. The view is offline and contains all 105,120 test-year RF scores.
- Check results/evaluation.json, episodes.csv, transfer.json, stream.json and verification.txt. The alert threshold is the full-precision RF_alert value in evaluation.json.
- The trained Spark pipelines and their saved validation/test predictions are in lake/models and lake/pred. The attached model card describes intended use.

## Reproduce with Linux or WSL2

Extract the ZIP before running. On Windows use a Linux shell in WSL2 with Docker Desktop integration. Keep CSV files unchanged. Work in a separate copy for retraining because generated paths are overwritten. A full rerun needs a local Spark-compatible Java installation, Python, several GB of free memory, and a local MongoDB service for the replay.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py
python src/check_models.py
docker compose up -d mongo
bash run_all.sh
~~~

The first verification uses only packaged inputs and outputs. Wait until MongoDB accepts connections before the full run. The replay uses a dedicated empty database named smogwatch_replay and refuses to clear existing collections. To keep earlier results use a fresh MongoDB instance and point MONGO_URI at that server. The replay resets only its generated file inbox and checkpoint in the local lake. No database credentials are included.

The reference run used Python 3.12, Java 21, Spark 3.5.3 and MongoDB 7.0.14. Spark ran locally with six threads for primary training, three for the station study and two for replay. Thread count, partition ordering, floating-point aggregation and hardware may affect fitted trees, exact thresholds and timings. The supplied snapshot is the source of the paper's reported results. The new evaluation reuses a previously analysed test year.

## Pipeline

| File in src | Purpose |
|---|---|
| 01_ingest_audit.py | CSV to station-partitioned bronze Parquet, local Hive catalog and audit |
| 02_prepare.py | Cleaning parameters, rolling features, labels and gold table |
| 03_train.py | Eight validation settings, three saved MLlib pipelines and a complete test grid |
| 04_evaluate.py | Hourly metrics, independent event eligibility, bootstrap and alert policy |
| 05_transfer.py | Three stations withheld per fold and an independently calibrated all-site comparator |
| 06_stream.py replay | Replay one historical week in 168 hourly batches and compare final scores |
| 08_figures.py | Figures from results and saved forecasts |
| 09_dashboard.py | One self-contained HTML view of the test year |
| check_models.py | Loads all three pipelines using either the packaged Dongsi sample or the regenerated gold table |
| verify.py | Independent rolling-window event, count and consistency checks |

The mapper and reducer run through a local Unix pipe. Hive uses a local embedded metastore. Kafka, YARN and HDFS were outside the executed prototype. The Kafka branch is experimental and needs a matching Spark Kafka connector and an hourly input grid.

### Optional experiments

After a full run, execute python src/07_scalability.py for replicated-load timing or python src/10_ablation.py for feature-group removal. Re-run python src/08_figures.py to plot those results. The revision does not reuse timings or ablation scores from the previous model. These long optional experiments are outside the revised results. The paper is a fixed experimental record. To prepare a different run for publication, update numerical macros using python src/paper_metrics.py and review all narrative numbers and settings manually.

### Adaptation

Read docs/DATA.md and docs/MODEL_CARD.md. A new city needs aligned hourly station grids, local training, fresh temporal cutoffs, new validation and local monitoring. Adapt the fixed dates, station counts, episode definition and dashboard before reusing the scripts. Do not apply the supplied Beijing model as a public alert service.

Code is MIT licensed. The UCI data are CC BY 4.0, S. Chen, https://doi.org/10.24432/C5RK5G. The IEEEtran class retains its own licence.
