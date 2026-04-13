.PHONY: install test test-all lint figures reproduce clean help

PYTHON ?= python
PYTEST ?= $(PYTHON) -m pytest

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Install package in editable mode with dev dependencies
	$(PYTHON) -m pip install -e ".[dev]"

test:  ## Run fast unit tests
	$(PYTEST) tests/unit/ -v

test-all:  ## Run all tests including slow integration tests
	$(PYTEST) tests/ -m "" -v

coverage:  ## Run all tests with coverage report
	$(PYTEST) tests/ -m "" --cov=gamma_gnn --cov-report=term-missing --cov-report=html

lint:  ## Run linter
	$(PYTHON) -m ruff check src/ tests/ scripts/

format:  ## Auto-format code
	$(PYTHON) -m ruff format src/ tests/ scripts/
	$(PYTHON) -m ruff check src/ tests/ scripts/ --fix

# ── Experiment reproduction ──

results/jacobian_regime_cross_dataset.json:  ## Jacobian regime analysis (PROTEINS, ENZYMES, DD)
	$(PYTHON) scripts/jacobian_regime_analysis.py --datasets PROTEINS ENZYMES DD

results/jacobian_deep_dive_proteins.json:  ## Jacobian deep dive (PROTEINS)
	$(PYTHON) scripts/jacobian_deep_dive.py --dataset PROTEINS

results/locality_vs_diffpool_proteins.json:  ## Locality vs DiffPool comparison
	$(PYTHON) scripts/locality_comparison.py --dataset PROTEINS

reproduce: results/jacobian_regime_cross_dataset.json \
           results/jacobian_deep_dive_proteins.json \
           results/locality_vs_diffpool_proteins.json  ## Reproduce all experiment results
	@echo "All results reproduced."

figures: reproduce  ## Generate thesis figures from results
	$(PYTHON) scripts/generate_figures.py

clean:  ## Remove generated files
	rm -rf outputs/ multirun/ figures/ data/ *.pt
	rm -rf __pycache__ .pytest_cache .coverage htmlcov .ruff_cache
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.egg-info" -type d -exec rm -rf {} + 2>/dev/null || true
