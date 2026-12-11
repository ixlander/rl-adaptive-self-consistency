# Run from an activated virtualenv (see README). Works with GNU make on Linux/macOS
# and Git Bash on Windows.
PYTHON ?= python
CONFIG ?= configs/default.yaml
export PYTHONHASHSEED := 0

.PHONY: help install install-dev test test-all coverage lint format typecheck check \
        data-checks experiments figures cross-model reproduce report demo demo-cli clean

help:
	@echo "make install | install-dev | test | test-all | coverage | lint | format | typecheck"
	@echo "make check | experiments | figures | cross-model | reproduce | demo | demo-cli | clean"
	@echo "  figures:   tables + figures from the committed results (~1 min)"
	@echo "  reproduce: re-run every experiment from scratch, then figures (~65 min CPU)"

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
	$(PYTHON) scripts/run_experiments.py --config $(CONFIG) --only data

# Runs only what is missing from results/ (idempotent).
experiments:
	$(PYTHON) scripts/run_experiments.py --config $(CONFIG)

figures:
	$(PYTHON) scripts/make_figures.py --config $(CONFIG)

# Bonus E10: Qwen-trained policies on Phi-4-mini (cache in data/cache/model2).
cross-model:
	$(PYTHON) scripts/run_cross_model.py --config $(CONFIG) --tag phi4mini \
		--model microsoft/Phi-4-mini-instruct --cache-dir data/cache/model2 $(FORCE)

# Full reproduction: recompute every result from the committed LLM caches (--force).
reproduce:
	$(PYTHON) scripts/run_experiments.py --config $(CONFIG) --force
	$(PYTHON) scripts/make_figures.py --config $(CONFIG)
	$(MAKE) cross-model FORCE=--force

# Report: LaTeX source in report/latex -> report/report.pdf (needs pdflatex + bibtex).
report:
	cd report/latex && pdflatex -interaction=nonstopmode main.tex && bibtex main \
		&& pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
	cp report/latex/main.pdf report/report.pdf

demo:
	$(PYTHON) -m streamlit run demo/app.py

demo-cli:
	$(PYTHON) demo/cli.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
