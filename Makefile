.DEFAULT_GOAL := help

.PHONY: help install test test-hooks check-release-hooks lint check-format \
	type-check check build docs docs-preview clean clean-build clean-pyc clean-test

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## pip install -e ".[dev]"
	pip install -e ".[dev]"

test: ## pytest with coverage
	coverage run -m pytest tests/
	coverage combine
	coverage report

test-hooks: ## build and run the deterministic C fault injectors
	PYMIZU_TEST_HOOKS=1 python setup.py build_ext --inplace --force
	PYTHONPATH=python python -m pytest tests/test_fault_hooks.py

check-release-hooks: ## rebuild release and prove all hook symbols are absent
	python setup.py build_ext --inplace
	PYTHONPATH=python python -c "from pymizu import _pymizu as m; assert not hasattr(m, '_test_fail')"
	@so=$$(PYTHONPATH=python python -c "from pymizu import _pymizu as m; print(m.__file__)"); \
	if nm "$$so" | grep 'pymizu_test_' >/dev/null; then \
		echo "release object contains pymizu_test_* symbols" >&2; exit 1; \
	fi

lint: ## ruff format + ruff check --fix
	ruff format python tests benchmarks
	ruff check --fix python tests benchmarks

check-format: ## ruff format --check + ruff check
	ruff format --check python tests benchmarks
	ruff check python tests benchmarks

type-check: ## pyrefly check
	pyrefly check

check: lint type-check test ## the pre-push gate

build: ## python -m build
	python -m build

docs: ## great-docs build
	great-docs build

docs-preview: ## great-docs preview
	great-docs preview

clean: clean-build clean-pyc clean-test ## clean-build clean-pyc clean-test

clean-build:
	rm -rf build/ dist/ *.egg-info python/*.egg-info

clean-pyc:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.py[co]" -delete

clean-test:
	rm -rf .pytest_cache/ .coverage* coverage.xml
