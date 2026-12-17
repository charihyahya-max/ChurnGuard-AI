# Convenience targets for macOS/Linux/WSL. On Windows use the PowerShell scripts in scripts/.
PYTHON ?= python
DATA   ?= data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv

.PHONY: install test lint train-fast train-full predict clean

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests

train-fast:
	$(PYTHON) -m src.train --data $(DATA) --mode fast

train-full:
	$(PYTHON) -m src.train --data $(DATA) --mode full

predict:
	$(PYTHON) -m src.predict --input $(INPUT)

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in map(pathlib.Path, ['.pytest_cache', '.ruff_cache'])]"
