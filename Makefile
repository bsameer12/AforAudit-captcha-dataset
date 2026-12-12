.PHONY: install collect synthetic split train verify predict pipeline clean

install:
	npm install
	python3 -m pip install -r requirements.txt

collect:
	node bin/collect.js --count 2000 --resume

synthetic:
	node bin/generate_synthetic.js --count 30000

split:
	python3 bin/make_split.py

train:
	python3 train/train.py --arch cnn --pretrain-epochs 14 --finetune-epochs 8

verify:
	python3 bin/verify_dataset.py

predict:
	python3 bin/predict.py --onnx models/captcha_ird_crnn.onnx images/00001.png

pipeline:
	./run_pipeline.sh

clean:
	rm -rf synthetic logs models/best.pt models/eval_smoke_onnx.json
