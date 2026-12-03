"""Deterministic C fault-injection seams (MIZU_TEST_HOOKS builds only)."""

import os
import subprocess
import sys

import numpy as np
import pytest

import pymizu
from pymizu import _pymizu

pytestmark = pytest.mark.skipif(
    not hasattr(_pymizu, "_test_fail"), reason="requires MIZU_TEST_HOOKS"
)


def new_pool():
    return _pymizu._pool_new(1, 8, 64, 64, 64, 512)


@pytest.mark.parametrize("site", ["task-wrapper", "result-tuple"])
def test_exec_submit_allocation_failure_releases_task_and_announce(site):
    h = new_pool()
    try:
        payload = _pymizu._task_frame(abs, (-1,), {})
        before = _pymizu._test_fail_hits(site)
        _pymizu._test_fail(site)
        with pytest.raises(MemoryError):
            h._exec_submit(payload)
        assert _pymizu._test_fail_hits(site) == before + 1
        rows = h.dump()["tasks"]
        assert [(row["status"], row["waiter"]) for row in rows] == [
            ("cancel", -1)
        ]
    finally:
        h.destroy()


@pytest.mark.parametrize("n", [0, 1])
def test_r_attrs_refcount_observer_covers_both_early_returns(n):
    # 0 rejects the frame shape; 1 injects frame_cols_new's allocation
    # failure. Only the observer's own reference may remain.
    before = _pymizu._test_fail_hits("frame-cols")
    assert _pymizu._test_r_attrs_early(n) == 1
    assert _pymizu._test_fail_hits("frame-cols") == before + n


def test_assert_expression_evaluates_only_in_debug_builds():
    expected = 1 if os.environ.get("PYMIZU_DEBUG") == "1" else 0
    assert _pymizu._test_assert_no_eval() == expected


@pytest.mark.skipif(
    os.environ.get("PYMIZU_DEBUG") != "1", reason="requires MIZU_DEBUG"
)
def test_debug_assert_aborts_with_file_and_line():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pymizu import _pymizu; _pymizu._test_assert_fail()",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "test_hooks.c:" in result.stderr
    assert "assertion failed: 0" in result.stderr


def test_pool_reservation_short_rewrite_is_rejected():
    h = new_pool()
    worker = _pymizu._pool_worker_join(h.token, 0)
    try:
        a = np.arange(70_000, dtype=np.float64)
        b = np.arange(70_000, dtype=np.float64) * 2
        spec = pymizu.call("numpy.add", a, b)
        before = _pymizu._test_fail_hits("short-rewrite")
        _pymizu._test_fail("short-rewrite")
        with pytest.raises(pymizu.MizuError, match="interop write mismatch"):
            h.submit(_pymizu._call_frame(spec))
        assert _pymizu._test_fail_hits("short-rewrite") == before + 1
        assert h.dump()["tasks"] == []
    finally:
        worker.leave()
        h.destroy()
