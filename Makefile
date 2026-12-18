.DEFAULT_GOAL := help

.PHONY: help install test test-hooks test-debug-hooks check-release-hooks \
	verify-vendor check-notes lint check-format type-check check build docs docs-preview clean \
	clean-build clean-pyc clean-test

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## pip install -e ".[dev]"
	pip install -e ".[dev]"

test: ## pytest with coverage
	coverage run -m pytest tests/
	coverage combine
	coverage report
	coverage erase

test-hooks: ## build and run the deterministic C fault injectors
	PYMIZU_TEST_HOOKS=1 python setup.py build_ext --inplace --force
	PYTHONPATH=python python -m pytest tests/test_fault_hooks.py

test-debug-hooks: ## build debug + hooks and run the full suite
	PYMIZU_DEBUG=1 PYMIZU_TEST_HOOKS=1 python setup.py build_ext --inplace --force
	PYMIZU_DEBUG=1 PYMIZU_TEST_HOOKS=1 PYTHONPATH=python python -m pytest

check-release-hooks: ## rebuild release and prove all hook symbols are absent
	PYMIZU_DEBUG= PYMIZU_TEST_HOOKS= PYMIZU_SANITIZE= python setup.py build_ext --inplace --force
	PYTHONPATH=python python -c "from pymizu import _pymizu as m; assert not any(hasattr(m, n) for n in ('_test_fail', '_test_fail_hits', '_test_pv_release', '_test_r_attrs_early', '_test_assert_no_eval', '_test_assert_fail', '_test_codec_fill', '_test_task_frame_fill', '_test_mapres_fill', '_test_ix_fill', '_test_ix_runner_fill', '_test_ix_attr_fill', '_test_ix_geometry', '_test_ix_nd_geometry', '_test_ix_np_fill', '_test_fc_err_reraise', '_test_layout_tree_fill', '_test_layout_check'))"
	@so=$$(PYTHONPATH=python python -c "from pymizu import _pymizu as m; print(m.__file__)"); \
	if nm "$$so" | grep -E 'pymizu_test_|mizu_stage_bytes_test_fail|mizu_pool_stop_test_hook|mizu_pool_rehome_test_hook|mizu_view_protect_test_hook|mizu_arrow_rows|mizu_assert|pymizu_assert' >/dev/null; then \
		echo "release object contains test-hook or debug assertion symbols" >&2; exit 1; \
	fi; \
	arrow_obj=$$(python -c 'import sysconfig; print("build/temp.%s-cpython-%s/release/src/vendor/libmizu/arrow.o" % (sysconfig.get_platform(), sysconfig.get_python_version().replace(".", "")))'); \
	if ! (nm "$$arrow_obj" 2>/dev/null || llvm-nm "$$arrow_obj" 2>/dev/null) | grep -E '_?mizu_arrow_write$$' >/dev/null; then \
		echo "release Arrow object lost production mizu_arrow_write" >&2; exit 1; \
	fi

verify-vendor: ## verify vendored sources and fixtures without regenerating
	python tools/verify_vendor.py

check-notes: ## verify AGENTS.md and dev/design against the tree
	python tools/check_agents_md.py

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
