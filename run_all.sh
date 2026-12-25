#!/usr/bin/env bash
set -euo pipefail; cd "$(dirname "$0")"
( cd data/raw && md5sum -c ../../docs/CHECKSUMS.md5 --quiet )
for s in 01_ingest_audit 02_prepare 03_train 04_evaluate 05_transfer_ablation; do python3 src/$s.py; done
cat data/raw/*.csv | python3 mapreduce/mapper.py | sort | python3 mapreduce/reducer.py > results/mapreduce_station.tsv
python3 src/06_stream.py replay; python3 src/07_scalability.py; python3 src/08_figures.py
