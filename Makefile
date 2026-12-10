SHELL := bash
.DEFAULT_GOAL := help

PYTHON ?= python
PKG := fieldsignal
VENV := .venv

ifeq ($(OS),Windows_NT)
  BIN := $(VENV)/Scripts
  # Old pip (24.0) needs the OS trust store when TLS is inspected; newer pip uses it by default.
  PIP_BOOTSTRAP ?= --use-feature=truststore
else
  BIN := $(VENV)/bin
  PIP_BOOTSTRAP ?=
endif
PY := $(BIN)/python

.PHONY: help setup requirements data features train evaluate app test lint format all clean

help: ## List targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

setup: ## Create .venv and install the package with pipeline and dev extras
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --quiet --upgrade pip $(PIP_BOOTSTRAP)
	$(PY) -m pip install --quiet -e ".[pipeline,dev]"

requirements: ## Export app requirements.txt from pyproject.toml
	$(PY) scripts/export_requirements.py

data: ## Download/build raw and processed data
	$(PY) -m $(PKG) data

features: ## Build features (past information only)
	$(PY) -m $(PKG) features

train: ## Train models and baselines
	$(PY) -m $(PKG) train

evaluate: ## Evaluate vs baseline and write app artifacts to data/app/
	$(PY) -m $(PKG) evaluate

app: ## Run the Streamlit app locally
	$(BIN)/streamlit run app/streamlit_app.py

test: ## Run tests (includes the AppTest smoke test)
	$(PY) -m pytest

lint: ## Ruff lint + format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format: ## Auto-format and fix lint issues
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

all: data features train evaluate ## Full pipeline

clean: ## Remove caches and processed data (keeps data/raw and data/app)
	rm -rf .pytest_cache .ruff_cache data/interim/* data/processed/*
