.PHONY: samples train-sample train-raw api lint test

PYTHON ?= python

samples:
	$(PYTHON) -m src.ingestion.make_samples

train-sample:
	$(PYTHON) -m src.models.train_all --mode sample --no-plots --no-markdown

train-raw:
	$(PYTHON) -m src.models.train_all --mode raw

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

lint:
	ruff check src tests flows

test:
	pytest -v
