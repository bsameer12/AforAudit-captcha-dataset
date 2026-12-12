#!/usr/bin/env python3
"""Evaluate a checkpoint or ONNX model on the real split and write a report."""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
IMG_H, IMG_W = 32, 128


def preprocess(path):
    im = Image.open(path).convert("L").resize((IMG_W, IMG_H), Image.BILINEAR)
    return (np.asarray(im, dtype=np.float32) / 127.5 - 1.0)[None, None]


def decode(logits):
    z = logits - logits.max(-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1, keepdims=True)
    ids = p.argmax(-1)
    out, probs, prev = [], [], 0
    for i, row in zip(ids, p):
        i = int(i)
        if i != 0 and i != prev:
            out.append(CHARSET[i - 1])
            probs.append(float(row[i]))
        prev = i
    return "".join(out), (min(probs) if probs else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "best.pt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "eval_report.json"))
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "split.csv"))) if r["split"] == args.split]
    if args.limit:
        rows = rows[: args.limit]

    if args.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        infer = lambda p: sess.run(None, {name: preprocess(p)})[0][0]
        backend = "onnx"
    else:
        import torch
        from train import CNNCTC
        ck = torch.load(args.ckpt, map_location="cpu")
        model = CNNCTC()
        model.load_state_dict(ck["model"])
        model.eval()
        def infer(p):
            with torch.no_grad():
                return model(torch.from_numpy(preprocess(p))).numpy()[0]
        backend = "torch"

    exact = char_ok = char_tot = 0
    pos_ok = Counter()
    confs = []
    failures = []
    for r in rows:
        pred, conf = decode(infer(os.path.join(ROOT, "images", r["filename"])))
        true = r["text"]
        exact += pred == true
        char_tot += len(true)
        char_ok += sum(a == b for a, b in zip(pred, true))
        for i, (a, b) in enumerate(zip(pred, true)):
            pos_ok[i] += a == b
        confs.append(conf)
        if pred != true:
            failures.append({"file": r["filename"], "true": true, "pred": pred, "conf": round(conf, 4)})

    n = len(rows)
    report = {
        "backend": backend,
        "split": args.split,
        "samples": n,
        "exact": exact / n,
        "char": char_ok / max(1, char_tot),
        "per_position": {str(k): v / n for k, v in sorted(pos_ok.items())},
        "mean_confidence": float(np.mean(confs)) if confs else None,
        "min_confidence": float(np.min(confs)) if confs else None,
        "failures": failures[:50],
        "n_failures": len(failures),
    }
    json.dump(report, open(args.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=2))
    for f in failures[:15]:
        print("  FAIL", f)


if __name__ == "__main__":
    main()
