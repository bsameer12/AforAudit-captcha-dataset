#!/usr/bin/env python3
"""
Train an IRD captcha CRNN+CTC model.

Pipeline
  1. Load 30k exact-distribution synthetic samples (same renderer as the portal).
  2. Pretrain the CRNN on synthetic, validating on real held-out samples.
  3. Fine-tune on the 1,600 real harvested samples.
  4. Evaluate on the 200 real test samples and the user's external sample.
  5. Export ONNX for the Rust OCR engine.

The dataset is intentionally small (2,000 real), so images are preloaded into
memory as uint8 tensors; I/O never dominates an epoch.
"""
import argparse
import csv
import json
import os
import random
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK = 0
NC = len(CHARSET) + 1
IMG_H, IMG_W = 32, 128

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def seed_all(s=1337):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def read_csv(path, img_dir, split=None):
    rows = list(csv.DictReader(open(path)))
    out = []
    for r in rows:
        if split and r.get("split") != split:
            continue
        out.append((os.path.join(img_dir, r["filename"]), r["text"]))
    return out


def load_images(items, limit=None):
    if limit:
        items = items[:limit]
    x = np.zeros((len(items), IMG_H, IMG_W), dtype=np.uint8)
    texts = []
    for i, (path, text) in enumerate(items):
        im = Image.open(path).convert("L").resize((IMG_W, IMG_H), Image.BILINEAR)
        x[i] = np.asarray(im, dtype=np.uint8)
        texts.append(text)
    return x, texts


def encode(text):
    return [CHARSET.index(c) + 1 for c in text]


def greedy_decode(logits):
    """logits: (T, C) or (B, T, C) -> list[str]"""
    if logits.dim() == 3:
        return [greedy_decode(t) for t in logits]
    ids = logits.argmax(-1).tolist()
    out, prev = [], BLANK
    for i in ids:
        if i != BLANK and i != prev:
            out.append(CHARSET[i - 1])
        prev = i
    return "".join(out)


class CNNCTC(nn.Module):
    """Convolutional CTC recognizer. No recurrent layer: much faster on CPU and
    stable, while the receptive field still spans a full glyph."""

    def __init__(self, nclass=NC):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.features = nn.Sequential(
            block(1, 32), block(32, 32), nn.MaxPool2d(2, 2),        # 16 x 64
            block(32, 64), block(64, 64), nn.MaxPool2d(2, 2),       # 8  x 32
            block(64, 128), block(128, 128), nn.MaxPool2d((2, 1), (2, 1)),  # 4 x 32
            block(128, 256), nn.MaxPool2d((2, 1), (2, 1)),          # 2 x 32
            block(256, 256),
        )
        self.head = nn.Conv1d(256, nclass, 1)

    def forward(self, x):
        f = self.features(x)          # B,256,2,32
        f = f.mean(2)                 # B,256,32
        return self.head(f).permute(0, 2, 1)  # B,32,C


class CRNN(nn.Module):
    def __init__(self, nclass=NC):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.cnn = nn.Sequential(
            block(1, 32), block(32, 32), nn.MaxPool2d(2, 2),        # 16 x 64
            block(32, 64), block(64, 64), nn.MaxPool2d(2, 2),       # 8  x 32
            block(64, 128), nn.MaxPool2d((2, 1), (2, 1)),           # 4  x 32
            block(128, 128), nn.MaxPool2d((2, 1), (2, 1)),          # 2  x 32
            block(128, 256),
        )
        self.rnn = nn.LSTM(256 * 2, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(512, nclass)

    def forward(self, x):
        f = self.cnn(x)                       # B,256,2,32
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
        f, _ = self.rnn(f)
        return self.fc(f)                     # B,32,C


def to_tensor(x_np, idx):
    x = torch.from_numpy(x_np[idx]).float().unsqueeze(1) / 127.5 - 1.0
    return x


def evaluate(model, x_np, texts, device, batch=256):
    model.eval()
    correct = 0
    char_correct = char_total = 0
    preds_all = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            xb = to_tensor(x_np, slice(i, i + batch)).to(device)
            logits = model(xb).cpu()
            preds = greedy_decode(logits)
            for p, t in zip(preds, texts[i:i + batch]):
                preds_all.append(p)
                correct += (p == t)
                char_total += len(t)
                char_correct += sum(a == b for a, b in zip(p, t))
    return correct / max(1, len(texts)), char_correct / max(1, char_total), preds_all


def make_loader(n, batch):
    order = np.random.permutation(n)
    for i in range(0, n, batch):
        yield order[i:i + batch]


def train_epoch(model, x_np, texts, device, ctc, opt, batch=128):
    model.train()
    total = 0.0
    nb = 0
    for idx in make_loader(len(texts), batch):
        xb = to_tensor(x_np, idx).to(device)
        target_texts = [texts[i] for i in idx]
        target_lens = torch.tensor([len(t) for t in target_texts], dtype=torch.long)
        targets = torch.tensor([c for t in target_texts for c in encode(t)], dtype=torch.long)
        logits = model(xb)                                  # B,T,C
        log_probs = logits.log_softmax(2).permute(1, 0, 2)  # T,B,C
        input_lens = torch.full((len(idx),), logits.size(1), dtype=torch.long)
        loss = ctc(log_probs.cpu(), targets, input_lens, target_lens)
        if not torch.isfinite(loss):
            opt.zero_grad()
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        total += loss.item()
        nb += 1
    return total / max(1, nb)


def run_stage(name, model, x_train, y_train, x_val, y_val, device, ctc, epochs, lr, batch, patience, best):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bad = 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        loss = train_epoch(model, x_train, y_train, device, ctc, opt, batch)
        sched.step()
        acc, char_acc, _ = evaluate(model, x_val, y_val, device)
        print(f"[{name}] ep {ep:02d}/{epochs} loss={loss:.4f} val_exact={acc:.4f} val_char={char_acc:.4f} ({time.time()-t0:.1f}s)")
        if acc > best["acc"]:
            best.update(acc=acc, char=char_acc, stage=name, epoch=ep)
            torch.save({"model": model.state_dict(), "charset": CHARSET, "img": [IMG_H, IMG_W], "arch": getattr(model, "_arch", "cnn")}, os.path.join(ROOT, "models", "best.pt"))
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"[{name}] early stop (no improvement for {patience} epochs)")
                break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-count", type=int, default=0, help="cap real train samples (debug)")
    ap.add_argument("--synth-count", type=int, default=0, help="cap synthetic samples (debug)")
    ap.add_argument("--pretrain-epochs", type=int, default=12)
    ap.add_argument("--finetune-epochs", type=int, default=15)
    ap.add_argument("--finetune-lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-pretrain", action="store_true")
    ap.add_argument("--arch", choices=["cnn", "crnn"], default="cnn")
    args = ap.parse_args()

    seed_all()
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("device:", device, "torch:", torch.__version__)

    split_rows = list(csv.DictReader(open(os.path.join(ROOT, "split.csv"))))
    by_split = {"train": [], "val": [], "test": []}
    for r in split_rows:
        by_split[r["split"]].append((os.path.join(ROOT, "images", r["filename"]), r["text"]))
    if args.real_count:
        by_split["train"] = by_split["train"][: args.real_count]

    print("real split:", {k: len(v) for k, v in by_split.items()})
    x_tr, y_tr = load_images(by_split["train"])
    x_va, y_va = load_images(by_split["val"])
    x_te, y_te = load_images(by_split["test"])

    synth_items = read_csv(os.path.join(ROOT, "synthetic", "labels.csv"), os.path.join(ROOT, "synthetic", "images"))
    if args.synth_count:
        synth_items = synth_items[: args.synth_count]
    print("synthetic:", len(synth_items))
    x_sy, y_sy = load_images(synth_items)

    model = (CNNCTC() if args.arch == "cnn" else CRNN()).to(device)
    model._arch = args.arch
    print("arch:", args.arch, "params:", sum(p.numel() for p in model.parameters()) / 1e6, "M")
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    best = {"acc": -1.0, "char": 0.0, "stage": None, "epoch": None}

    if not args.no_pretrain:
        best = run_stage(
            "pretrain", model, x_sy, y_sy, x_va, y_va, device, ctc,
            args.pretrain_epochs, 1e-3, args.batch, 4, best,
        )
        ck = torch.load(os.path.join(ROOT, "models", "best.pt"), map_location="cpu")
        model.load_state_dict(ck["model"])

    best = run_stage(
        "finetune", model, x_tr, y_tr, x_va, y_va, device, ctc,
        args.finetune_epochs, args.finetune_lr, max(32, args.batch // 2), 5, best,
    )
    ck = torch.load(os.path.join(ROOT, "models", "best.pt"), map_location="cpu")
    model.load_state_dict(ck["model"])
    model.to(device)

    test_acc, test_char, preds = evaluate(model, x_te, y_te, device)
    print(f"\n[TEST] exact={test_acc:.4f} char={test_char:.4f}")
    for p, t in list(zip(preds, y_te))[:10]:
        print(f"  pred={p} true={t} {'OK' if p == t else 'X'}")

    # External sample (the user's real portal captcha, known answer J1JM).
    ext = os.path.join(ROOT, "external", "ird_sample_J1JM.png")
    ext_result = None
    if os.path.exists(ext):
        ex = np.zeros((1, IMG_H, IMG_W), dtype=np.uint8)
        ex[0] = np.asarray(Image.open(ext).convert("L").resize((IMG_W, IMG_H), Image.BILINEAR))
        _, _, ep = evaluate(model, ex, ["J1JM"], device)
        ext_result = {"pred": ep[0], "true": "J1JM", "ok": ep[0] == "J1JM"}
        print("[EXTERNAL]", ext_result)

    metrics = {
        "device": str(device),
        "arch": args.arch,
        "real_split": {k: len(v) for k, v in by_split.items()},
        "synthetic_used": len(synth_items),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "best": best,
        "test_exact": test_acc,
        "test_char": test_char,
        "external": ext_result,
        "charset": CHARSET,
        "img_hw": [IMG_H, IMG_W],
        "torch": torch.__version__,
    }
    json.dump(metrics, open(os.path.join(ROOT, "models", "metrics.json"), "w"), indent=2)
    open(os.path.join(ROOT, "models", "charset.txt"), "w").write(CHARSET + "\n")

    # ONNX export
    model.eval().cpu()
    dummy = torch.zeros(1, 1, IMG_H, IMG_W)
    onnx_path = os.path.join(ROOT, "models", "captcha_ird_crnn.onnx")
    torch.onnx.export(
        model, dummy, onnx_path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
    )
    print("exported:", onnx_path, os.path.getsize(onnx_path) // 1024, "KB")
    print("metrics:", json.dumps(metrics, indent=2))

    # Keep a human-readable report.
    with open(os.path.join(ROOT, "training_report.md"), "w") as f:
        f.write("# IRD captcha model training report\n\n")
        f.write(f"- Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- Device: `{device}`\n")
        f.write(f"- Real split: {metrics['real_split']}\n")
        f.write(f"- Synthetic pretrain samples: {len(synth_items)}\n")
        f.write(f"- Parameters: {metrics['params_m']} M\n")
        f.write(f"- Best real-val exact: {best['acc']:.4f} (stage `{best['stage']}`, epoch {best['epoch']})\n")
        f.write(f"- Real test exact: {test_acc:.4f}\n")
        f.write(f"- Real test char accuracy: {test_char:.4f}\n")
        if ext_result:
            f.write(f"- External sample `J1JM`: predicted `{ext_result['pred']}` ({'correct' if ext_result['ok'] else 'wrong'})\n")
        f.write("\n## Label distribution\n\n")
        f.write(str(Counter("".join(y_te))) + "\n")


if __name__ == "__main__":
    main()
