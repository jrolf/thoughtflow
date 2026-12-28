# Shortcuts for the everyday contributor commands. See CONTRIBUTING.md.
# Activate your virtual environment first, or override: make test PYTHON=python3

PYTHON ?= python

.PHONY: help install-dev test lint check docs-serve

help:
	@echo "make install-dev  Install dev dependencies and git hooks"
	@echo "make test         Run the unit tests"
	@echo "make lint         Run the ruff bug-catcher"
	@echo "make check        Lint, then test (run this before a PR)"
	@echo "make docs-serve   Serve the docs locally (needs: pip install -e '.[docs]')"

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"
	$(PYTHON) -m prek install

test:
	$(PYTHON) -m pytest tests/unit/

lint:
	$(PYTHON) -m ruff check src/ tests/

check: lint test

docs-serve:
	$(PYTHON) -m mkdocs serve
