"""Wheel smoke test, run by cibuildwheel's test-command.

Runs against the installed wheel with no repo code on sys.path: proves the
extension imports and the full spawn / stage / execute / publish / collect
path works from the wheel alone (workers are `python -m pymizu.worker` from
the same install).
"""

import pymizu
from pymizu import _pymizu

assert not any(
    hasattr(_pymizu, name)
    for name in (
        "_test_fail",
        "_test_fail_hits",
        "_test_r_attrs_early",
        "_test_assert_no_eval",
        "_test_assert_fail",
    )
)

with pymizu.Pool.create(2) as pool:
    task = pool.submit(pow, 2, 16)
    result = task.collect(timeout=30)
    assert result == 65536, result

print(f"pymizu {pymizu.__version__}: pool round trip OK")
