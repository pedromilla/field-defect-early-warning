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
# nlp (torch, sentence-transformers, BERTopic) is heavy: CI installs EXTRAS=pipeline,dev.
EXTRAS ?= pipeline,nlp,dev

.PHONY: help setup requirements data features train evaluate figures app test lint format all clean

help: ## List targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

setup: ## Create .venv and install the package with $(EXTRAS) extras
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --quiet --upgrade pip $(PIP_BOOTSTRAP)
	$(PY) -m pip install --quiet -e ".[$(EXTRAS)]"

requirements: ## Export app requirements.txt from pyproject.toml
	$(PY) scripts/export_requirements.py

data: ## Download/build raw and processed data
	$(PY) -m $(PKG) data

features: ## Failure-mode topics: embeddings (cached), BERTopic, assignment, 2D map
	$(PY) -m $(PKG) features

train: ## Early-warning signals: rolling GLM, CUSUM, baselines, Weibull
	$(PY) -m $(PKG) train

evaluate: ## Backtest against recalls: baselines, LightGBM, priority
	$(PY) -m $(PKG) evaluate

figures: ## App charts as PNG in reports/figures/ (needs Chrome or Chromium)
	$(PY) -m $(PKG).figures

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
