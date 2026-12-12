#!/usr/bin/env bash
# End-to-end, idempotent pipeline: harvest -> synthesize -> split -> train -> export.
set -euo pipefail
cd "$(dirname "$0")"

REAL_TARGET="${REAL_TARGET:-2000}"
SYNTH_TARGET="${SYNTH_TARGET:-30000}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-14}"
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-8}"

real_count=0
[ -f labels.csv ] && real_count=$(($(wc -l < labels.csv) - 1))
if [ "$real_count" -lt "$REAL_TARGET" ]; then
  echo "==> harvesting $REAL_TARGET real samples (have $real_count)"
  node bin/collect.js --count "$REAL_TARGET" --resume
else
  echo "==> real dataset complete ($real_count)"
fi

synth_count=0
[ -f synthetic/labels.csv ] && synth_count=$(($(wc -l < synthetic/labels.csv) - 1))
if [ "$synth_count" -lt "$SYNTH_TARGET" ]; then
  echo "==> generating $SYNTH_TARGET synthetic samples (have $synth_count)"
  node bin/generate_synthetic.js --count "$SYNTH_TARGET"
else
  echo "==> synthetic dataset complete ($synth_count)"
fi

echo "==> split"
python3 bin/make_split.py

echo "==> train"
python3 train/train.py --arch cnn \
  --pretrain-epochs "$PRETRAIN_EPOCHS" \
  --finetune-epochs "$FINETUNE_EPOCHS"

echo "==> sanity predictions"
python3 bin/predict.py images/00001.png images/00002.png images/00003.png
python3 bin/predict.py --onnx models/captcha_ird_crnn.onnx images/00001.png images/00002.png

echo "==> done. See models/metrics.json and training_report.md"
