#!/usr/bin/env python3
"""Hadoop Streaming mapper: raw CSV line -> station \t sum,count,heavy"""
import csv, sys
for row in csv.reader(sys.stdin):
    if len(row) != 18 or row[0] == "No" or row[5] == "NA":
        continue
    v = float(row[5]); print(f"{row[17]}\t{v},1,{int(v > 150)}")
