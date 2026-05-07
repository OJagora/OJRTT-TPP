PYTHON ?= python
PIP_INSTALL ?= $(PYTHON) -m pip install

.PHONY: install lint test train evaluate format

install:
	$(PIP_INSTALL) -e .[dev,notebooks]

lint:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m black --check src tests scripts
	$(PYTHON) -m mypy src

format:
	$(PYTHON) -m black src tests scripts
	$(PYTHON) -m ruff check --fix src tests scripts

test:
	$(PYTHON) -m pytest

train:
	$(PYTHON) scripts/train.py

evaluate:
	$(PYTHON) scripts/evaluate.py
