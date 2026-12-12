# Model

`captcha_ird_crnn.onnx` — convolutional CTC recognizer trained for the IRD
taxpayer-portal captcha.

| | |
|---|---|
| Architecture | `CNNCTC` (5 conv stages + 1×1 Conv1d head, no RNN) |
| Parameters | 1.18 M |
| Input | `float32[1, 1, 32, 128]`, grayscale, `x/127.5 - 1.0` |
| Output | `float32[1, 32, 37]` logits |
| Charset | `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ` (index 0 = CTC blank) |
| Decode | argmax → collapse repeats → drop blank |
| Size | ~4.6 MB |
| Runtime | CPU, ~1 ms/image |

## Training

Pretrained on 30,000 synthetic samples produced by the portal's own
`getRandomForCaptcha()` / `drawCaptcha()` renderer, then fine-tuned on 1,600 real
harvested images. See `../training_report.md` and `metrics.json` for the exact
run.

Final results (ONNX, 200 held-out real images): **99.5% exact**, **99.88%**
character accuracy, per-position 100 / 100 / 99.5 / 100%. The external `J1JM`
sample decodes correctly at 0.9987 confidence. One failure (`QVFC → QVPC`).

## Reproduce

```bash
node ../bin/generate_synthetic.js --count 30000
python3 ../bin/make_split.py
python3 ../train/train.py --arch cnn --pretrain-epochs 14 --finetune-epochs 8
```

`best.pt` is intentionally not committed (see `../.gitignore`); the ONNX export
is the distributable artifact.
