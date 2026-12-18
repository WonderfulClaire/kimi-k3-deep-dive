.PHONY: help setup test report clean

PYTHON ?= python3

help: ## Show available commands
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Install editable package with dev and mechanism dependencies
	$(PYTHON) -m pip install -e ".[dev,mechanisms]"

test: ## Run unit and mechanism verification tests
	pytest -q

report: ## Regenerate CPU mechanism numerical report (KDA, AttnRes, MoE, ledger)
	PYTHONPATH=src $(PYTHON) scripts/run_mechanism_lab.py --out reports/mechanisms

clean: ## Remove temporary caches and build artifacts
	rm -rf .pytest_cache build dist *.egg-info
