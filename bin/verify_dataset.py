#!/usr/bin/env python3
"""Verify dataset integrity: counts, dimensions, charset, duplicates, split coverage."""
import csv
import hashlib
import os
import sys
from collections import Counter

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def main():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "labels.csv"))))
    errors = []

    if not rows:
        errors.append("labels.csv is empty")

    files = {r["filename"] for r in rows}
    on_disk = {f for f in os.listdir(os.path.join(ROOT, "images")) if f.endswith(".png")}
    if files != on_disk:
        errors.append(f"file set mismatch: missing={len(files - on_disk)} extra={len(on_disk - files)}")

    hashes = set()
    sizes = Counter()
    chars = Counter()
    lengths = Counter()
    dupes = 0
    for r in rows:
        p = os.path.join(ROOT, "images", r["filename"])
        if not os.path.exists(p):
            errors.append(f"missing {r['filename']}")
            continue
        sizes[Image.open(p).size] += 1
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        dupes += h in hashes
        hashes.add(h)
        t = r["text"]
        lengths[len(t)] += 1
        chars.update(t)
        if any(c not in CHARSET for c in t):
            errors.append(f"bad charset in {r['filename']}: {t}")

    split = list(csv.DictReader(open(os.path.join(ROOT, "split.csv"))))
    split_counts = Counter(r["split"] for r in split)
    split_files = {r["filename"] for r in split}
    if split_files != files:
        errors.append("split.csv does not cover exactly the dataset")

    print("dataset:", len(rows), "images")
    print("dimensions:", dict(sizes))
    print("label lengths:", dict(lengths))
    print("charset coverage:", len(chars), "/ 36")
    print("duplicate images:", dupes)
    print("unique codes:", len({r['text'] for r in rows}))
    print("split:", dict(split_counts))
    if errors:
        print("\nERRORS:")
        for e in errors:
            print(" -", e)
        sys.exit(1)
    print("\nOK: dataset is consistent")


if __name__ == "__main__":
    main()
