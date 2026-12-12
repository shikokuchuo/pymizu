"""The stock-pickle fallback: without cloudpickle, task callables are
importable references only (cloudpickle lifts that when installed). The
suite's environment has cloudpickle, so this runs in a subprocess whose
PYTHONPATH shim makes ``import cloudpickle`` raise ImportError — the
first dump then falls back to stock pickle in both the driver and its
spawned workers (the test_no_numpy.py pattern)."""

import os
import pathlib
import subprocess
import sys
import textwrap


def _run_without_cloudpickle(tmp_path, script):
    (tmp_path / "cloudpickle.py").write_text(
        'raise ImportError("cloudpickle blocked by test")\n'
    )
    env = dict(os.environ)
    prev = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(tmp_path) if not prev else str(tmp_path) + os.pathsep + prev
    )
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env=env,
        cwd=pathlib.Path(__file__).parent.parent,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr


def test_submit_without_cloudpickle(tmp_path):
    _run_without_cloudpickle(
        tmp_path,
        """
        import numpy as np

        import pymizu
        from tests.helpers import chan_pair, identity

        host, peer = chan_pair()
        try:
            value = np.arange(4096, dtype=np.float64).reshape(64, 64)
            assert host.send(value) is None
            out = peer.recv(timeout=5)
            np.testing.assert_array_equal(out, value)
            assert out.flags.writeable
        finally:
            host.destroy()
            peer.destroy()

        p = pymizu.Pool.create(1)
        try:
            # importable references pickle fine under stock pickle, through
            # both the task stager and the map descriptor's shared helper
            assert p.submit(identity, 41).collect(timeout=10) == 41
            assert p.map(identity, [1, 2, 3]).collect(timeout=10) == [1, 2, 3]
            # a closure does not: stock pickle sends by reference only
            try:
                p.submit(lambda x: x + 1, 1)
            except Exception:
                pass
            else:
                raise AssertionError("a lambda must not pickle")
        finally:
            p.stop()
        """,
    )
