PY ?= .venv/bin/python

.PHONY: setup labels train predict evaluate compare test all

setup:            ## create the virtualenv and install the package
	python3 -m venv .venv && $(PY) -m pip install -U pip && $(PY) -m pip install -e ".[dev]"

labels:           ## recover held-out test labels from the public UCI release
	$(PY) scripts/fetch_test_labels.py

train:            ## fit the full pipeline -> models/pipeline.joblib
	$(PY) -m bankruptcy train

predict:          ## write reports/submission.csv for the competition test set
	$(PY) -m bankruptcy predict

evaluate:         ## figures + reports/RESULTS.md
	$(PY) -m bankruptcy evaluate

compare:          ## stacking designs per subgroup + no-clustering ablation
	$(PY) -m bankruptcy compare

test:
	$(PY) -m pytest -q

all: train predict evaluate
