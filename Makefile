# Run from an activated virtualenv (see README). Works with GNU make on Linux/macOS
# and Git Bash on Windows.
PYTHON ?= python
CONFIG ?= configs/default.yaml
export PYTHONHASHSEED := 0

.PHONY: help install install-dev test test-all coverage lint format typecheck check \
        data-checks experiments figures reproduce demo demo-cli clean

help:
	@echo "make install | install-dev | test | test-all | coverage | lint | format | typecheck"
	@echo "make check | experiments | figures | reproduce | demo | demo-cli | clean"

install:
	$(PYTHON) -m pip install -r requirements.txt && $(PYTHON) -m pip install -e . --no-deps

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt && $(PYTHON) -m pip install -e . --no-deps
	pre-commit install

test:
	$(PYTHON) -m pytest -q

test-all:
	$(PYTHON) -m pytest -q -m "slow or not slow"

coverage:
	$(PYTHON) -m pytest -q -m "slow or not slow" --cov --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

typecheck:
	$(PYTHON) -m mypy

check: lint typecheck test-all

data-checks:
	$(PYTHON) scripts/data_checks.py --config $(CONFIG)

experiments:
	$(PYTHON) scripts/run_experiments.py --config $(CONFIG)

figures:
	$(PYTHON) scripts/make_figures.py --config $(CONFIG)

reproduce: experiments figures

demo:
	$(PYTHON) -m streamlit run demo/app.py

demo-cli:
	$(PYTHON) demo/cli.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
