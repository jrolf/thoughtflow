# Shortcuts for the everyday contributor commands. See CONTRIBUTING.md.
# Activate your virtual environment first, or override: make test PYTHON=python3

PYTHON ?= python

.PHONY: help install-dev test lint check check-legacy docs-serve

help:
	@echo "make install-dev  Install dev dependencies and git hooks"
	@echo "make test         Run the unit tests"
	@echo "make lint         Run the ruff bug-catcher"
	@echo "make check        Lint, then test (run this before a PR)"
	@echo "make check-legacy Run released versions' tests against this code (needs git tags)"
	@echo "make docs-serve   Serve the docs locally (needs: pip install -e '.[docs]')"

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"
	$(PYTHON) -m prek install

test:
	$(PYTHON) -m pytest tests/unit/

lint:
	$(PYTHON) -m ruff check src/ tests/

check: lint test

# Backward compatibility guard: the unit tests of released versions must still
# pass against the current source. Local only, because CI checks out no tags.
#
# The only deselected tests are ones whose expectation was deliberately changed:
#   test_unsupported_service_is_refused  chat() now supports the service it used
#                                        as an example of an unsupported one.
#                                        Applies to v0.3.2 and v0.3.3 only;
#                                        v0.3.4 already uses nosuch:model.
#   TestLLMConstructorOptions (v0.3.3)   0.3.3 made misnamed options raise; they
#                                        warn again, as in 0.3.2 and earlier.
LEGACY_UNSUPPORTED = --deselect tests/unit/test_llm_chat.py::TestNonStreaming::test_unsupported_service_is_refused
LEGACY_OPTIONS = tests/unit/test_llm.py::TestLLMConstructorOptions
LEGACY_V033 = \
	--deselect $(LEGACY_OPTIONS)::test_timeout_raises_with_request_timeout_hint \
	--deselect $(LEGACY_OPTIONS)::test_api_key_raises_with_key_hint \
	--deselect $(LEGACY_OPTIONS)::test_max_retries_raises \
	--deselect $(LEGACY_OPTIONS)::test_retries_raises \
	--deselect $(LEGACY_OPTIONS)::test_misnamed_key_inside_default_params_raises

check-legacy:
	@set -e; \
	work="$$(mktemp -d)"; \
	trap 'rm -rf "$$work"' EXIT; \
	for tag in v0.3.2 v0.3.3 v0.3.4; do \
		echo "== $$tag tests against current src"; \
		mkdir "$$work/$$tag"; \
		git archive --output="$$work/$$tag.tar" $$tag tests examples pyproject.toml; \
		tar -x -C "$$work/$$tag" -f "$$work/$$tag.tar"; \
		extra=""; \
		unsupported=""; \
		if [ "$$tag" = "v0.3.2" ] || [ "$$tag" = "v0.3.3" ]; then unsupported="$(LEGACY_UNSUPPORTED)"; fi; \
		if [ "$$tag" = "v0.3.3" ]; then extra="$(LEGACY_V033)"; fi; \
		(cd "$$work/$$tag" && PYTHONPATH="$(CURDIR)/src" $(PYTHON) -m pytest tests/unit -q -p no:cacheprovider $$unsupported $$extra); \
	done

docs-serve:
	$(PYTHON) -m mkdocs serve
