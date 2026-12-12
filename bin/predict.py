#!/usr/bin/env python3
"""Predict IRD captchas from image files.

    python3 bin/predict.py images/00001.png
    python3 bin/predict.py --onnx models/captcha_ird_crnn.onnx images/00001.png
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
IMG_H, IMG_W = 32, 128


def preprocess(path):
    im = Image.open(path).convert("L").resize((IMG_W, IMG_H), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return x[None, None, :, :]


def decode_logits(logits):
    """logits: (T, C). Returns (text, min_char_prob)."""
    z = logits - logits.max(-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1, keepdims=True)
    ids = p.argmax(-1)
    out, probs = [], []
    prev = 0
    for i, prob_row in zip(ids, p):
        i = int(i)
        if i != 0 and i != prev:
            out.append(CHARSET[i - 1])
            probs.append(float(prob_row[i]))
        prev = i
    return "".join(out), (min(probs) if probs else 0.0)


def run_onnx(paths, model_path):
    import onnxruntime as ort
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    for path in paths:
        logits = sess.run(None, {name: preprocess(path)})[0][0]
        text, conf = decode_logits(logits)
        print(json.dumps({"file": path, "text": text, "confidence": round(conf, 4)}))


def run_torch(paths, ckpt_path):
    import torch
    from train import CNNCTC

    ck = torch.load(ckpt_path, map_location="cpu")
    model = CNNCTC()
    model.load_state_dict(ck["model"])
    model.eval()
    for path in paths:
        with torch.no_grad():
            logits = model(torch.from_numpy(preprocess(path))).numpy()[0]
        text, conf = decode_logits(logits)
        print(json.dumps({"file": path, "text": text, "confidence": round(conf, 4)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "best.pt"))
    args = ap.parse_args()
    if args.onnx:
        run_onnx(args.images, args.onnx)
    else:
        run_torch(args.images, args.ckpt)


if __name__ == "__main__":
    main()
