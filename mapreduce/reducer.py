#!/usr/bin/env python3
"""Reducer (also usable as combiner: sums are associative) -> station \t sum,count,heavy"""
import sys
key, acc = None, [0.0, 0, 0]
def emit():
    if key is not None: print(f"{key}\t{acc[0]},{acc[1]},{acc[2]}")
for line in sys.stdin:
    k, v = line.rstrip("\n").split("\t"); a, b, c = v.split(",")
    if k != key: emit(); key, acc = k, [0.0, 0, 0]
    acc[0] += float(a); acc[1] += int(b); acc[2] += int(c)
emit()
