#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SPARK_LOCAL_IP=127.0.0.1 OPENBLAS_NUM_THREADS=1
export SMOG_MASTER='local[6]'
( cd data/raw && md5sum -c ../../docs/CHECKSUMS.md5 --quiet )
for step in 01_ingest_audit 02_prepare 03_train 04_evaluate; do python3 "src/$step.py"; done
SMOG_MASTER='local[3]' python3 src/05_transfer.py
cat data/raw/*.csv | python3 mapreduce/mapper.py | sort | python3 mapreduce/reducer.py > results/mapreduce_station.tsv
SMOG_MASTER='local[2]' python3 src/06_stream.py replay
python3 src/08_figures.py
python3 src/09_dashboard.py
python3 src/verify.py
