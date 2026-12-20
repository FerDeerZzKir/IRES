.PHONY: install install-lm warmup features train sanity demo predict all screen clean
install:    ; pip install -r requirements.txt
install-lm: ; pip install -r requirements-lm.txt
warmup:     ; python scripts/00_warmup.py
features:   ; python scripts/01_features.py
train:      ; python scripts/02_train_cv.py --negatives data/interim/negatives.csv
sanity:     ; python scripts/02_train_cv.py --negatives data/interim/negatives.csv --sanity
embed:      ; python scripts/05_lm_embed.py
finetune:   ; python scripts/06_lm_finetune.py
ensemble:   ; python scripts/07_ensemble.py
demo:       ; python scripts/04_export_demo.py
predict:    ; python scripts/03_predict.py
all: warmup features train demo predict
screen:     ; python scripts/08_screen.py --fasta $(FASTA)
clean:      ; rm -rf data/processed/*.gz data/interim/* models/*.pkl models/lm reports/*.json demo/data.js
