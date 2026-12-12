#!/usr/bin/env python3
"""Create a deterministic train/val/test split from labels.csv."""
import csv
import random
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(ROOT, "labels.csv"))))
idx = list(range(len(rows)))
random.Random(1337).shuffle(idx)
n_val = int(len(rows) * 0.10)
n_test = int(len(rows) * 0.10)
test = set(idx[:n_test])
val = set(idx[n_test:n_test + n_val])

out = os.path.join(ROOT, "split.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["filename", "text", "split"])
    counts = {"train": 0, "val": 0, "test": 0}
    for i, r in enumerate(rows):
        split = "test" if i in test else "val" if i in val else "train"
        counts[split] += 1
        w.writerow([r["filename"], r["text"], split])
print("wrote", out, counts)
