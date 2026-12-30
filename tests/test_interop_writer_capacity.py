"""Release-capacity canaries for the interchange writers."""

import numpy as np
import pytest
from tests.helpers import foreign_pair, mizt_layout, raw_pool

import pymizu
from pymizu import _pymizu

pytestmark = pytest.mark.skipif(
    not hasattr(_pymizu, "_test_ix_fill"), reason="requires MIZU_TEST_HOOKS"
)


def check_canaries(fill, *args):
    rc, size = fill(*args, 0)
    assert rc == -1
    assert size > 0
    assert fill(*args, size) == (0, size)
    assert fill(*args, size - 1) == (-1, size)


@pytest.mark.parametrize(
    "value",
    [
        list(range(40)),
        {"strings": ["a", None, "bc"], "payload": b"xyz"},
        np.arange(12, dtype=np.float64).reshape(3, 4),
    ],
)
def test_interchange_fill_capacity_canaries(value):
    check_canaries(_pymizu._test_ix_fill, value)


def test_frame_column_fill_capacity_canaries():
    pa = pytest.importorskip("pyarrow")
    table = pa.table(
        {
            "f64": pa.array([1.5, None, 3.5]),
            "i32": pa.array([1, None, 3], type=pa.int32()),
            "i64": pa.array([1, None, 3], type=pa.int64()),
            "u64": pa.array([1, None, 3], type=pa.uint64()),
            "bool": pa.array([True, None, False]),
            "str": pa.array(["a", None, "c"]),
            "dict": pa.array(["u", None, "w"]).dictionary_encode(),
            "date": pa.array([19000, None, 19002], type=pa.date32()),
            "date64": pa.array(
                [106751991167 * 86400000, None, -86400000], type=pa.date64()
            ),
            "ts": pa.array(
                [1700000000000000, None, 1700000000000002],
                type=pa.timestamp("us"),
            ),
            "duration": pa.array([1000, None, 1002], type=pa.duration("us")),
        }
    )
    check_canaries(_pymizu._test_ix_fill, pymizu.Frame.from_arrow(table))


def test_runner_fill_capacity_canaries():
    check_canaries(_pymizu._test_ix_runner_fill, "/mizu_canary")


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("labels", ("a", None, "bc")),
        (
            "dimnames",
            ((("r1", "r2"), ("c1", "c2")), ("rows", "columns")),
        ),
        ("frame", ("a", "b")),
    ],
)
def test_attribute_blob_capacity_canaries(kind, value):
    check_canaries(_pymizu._test_ix_attr_fill, kind, value)


def test_vector_and_nd_geometry_overflow():
    assert _pymizu._test_ix_geometry(2, 4) == 8
    assert _pymizu._test_ix_geometry(2**64 - 1, 2) == -1
    assert _pymizu._test_ix_nd_geometry((2, 3), 8, 8) == (6, 48)
    assert _pymizu._test_ix_nd_geometry((2**62, 4), 8, 8) == -1
    assert _pymizu._test_ix_nd_geometry((2**62, 2), 8, 1) == -1
    assert _pymizu._test_ix_nd_geometry((2, -1), 8, 8) == -1


def test_layout_tree_fill_capacity_canaries():
    value = {
        "outer": {
            "strings": ["a", None, "bc"],
            "matrix": np.arange(6, dtype=np.int32).reshape(2, 3),
        },
        "tail": [1, 2.5, b"xyz"],
        "tensor": _pymizu._tensor_view(
            mizt_layout(2, 32, 1, [2], [1], bytes(8))
        ),
    }
    check_canaries(_pymizu._test_layout_tree_fill, value)


class ShortLabels:
    def __init__(self):
        self.calls = 0

    def __len__(self):
        return 2

    def __getitem__(self, index):
        self.calls += 1
        if index >= 2:
            raise IndexError(index)
        return ("long-label" if self.calls <= 2 else "x") + str(index)


def test_short_attribute_callback_is_rejected_without_overwrite():
    labels = ShortLabels()
    rc, size = _pymizu._test_ix_attr_fill("labels", labels, 0)
    assert rc == -1
    assert size > 0


def test_interchange_underwrite_is_unpublished_and_next_send_succeeds():
    h, p = foreign_pair()
    value = list(range(400))
    try:
        before = _pymizu._test_fail_hits("short-rewrite")
        _pymizu._test_fail("short-rewrite")
        with pytest.raises(pymizu.MizuError, match="interop write mismatch"):
            h.send(value)
        assert _pymizu._test_fail_hits("short-rewrite") == before + 1
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        assert h.send(value) is None
        assert p.recv(timeout=5) == value
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.parametrize("rows", [2, 400])
def test_arrow_frame_underwrite_is_unpublished_and_next_send_succeeds(rows):
    pa = pytest.importorskip("pyarrow")
    h, p = foreign_pair(caps=7)
    value = pa.table({"a": pa.array(range(rows), type=pa.int32())})
    try:
        before = _pymizu._test_fail_hits("short-rewrite")
        _pymizu._test_fail("short-rewrite")
        with pytest.raises(
            pymizu.MizuError, match="Arrow interchange write mismatch"
        ):
            h.send(value)
        assert _pymizu._test_fail_hits("short-rewrite") == before + 1
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        assert h.send({"after": 1}) is None
        assert p.recv(timeout=5) == {"after": 1}
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.parametrize("rows", [2, 400])
def test_arrow_column_underwrite_is_unpublished_and_next_send_succeeds(rows):
    pa = pytest.importorskip("pyarrow")
    h, p = foreign_pair(caps=7)
    value = pa.array([f"x{i}" for i in range(rows)], type=pa.string())
    try:
        before = _pymizu._test_fail_hits("short-rewrite")
        _pymizu._test_fail("short-rewrite")
        with pytest.raises(
            pymizu.MizuError, match="Arrow interchange write mismatch"
        ):
            h.send(value)
        assert _pymizu._test_fail_hits("short-rewrite") == before + 1
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        assert h.send({"after": 1}) is None
        assert p.recv(timeout=5) == {"after": 1}
    finally:
        p.destroy()
        h.destroy()


def test_frame_root_blob_underwrite_is_unpublished_and_next_send_succeeds():
    pytest.importorskip("pyarrow")
    n = 20000
    value = _pymizu._frame_rebuild(
        ["i"], [("i", list(range(n)))], [f"r{k}" for k in range(n)]
    )
    h, p = foreign_pair(caps=7)
    try:
        before = _pymizu._test_fail_hits("short-rewrite")
        _pymizu._test_fail("short-rewrite")
        with pytest.raises(pymizu.MizuError, match="root blob write mismatch"):
            h.send(value)
        assert _pymizu._test_fail_hits("short-rewrite") == before + 1
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        assert h.send(value) is None
        assert p.recv(timeout=10).row_names[:2] == ["r0", "r1"]
    finally:
        p.destroy()
        h.destroy()


def test_runner_underwrite_is_unpublished_and_next_submit_succeeds():
    h = raw_pool()
    worker = None
    try:
        worker = _pymizu._pool_worker_join(h.token, 0)
        runner = _pymizu._runner_frame("not-a-region", 0, 1, None)
        before = _pymizu._test_fail_hits("short-rewrite")
        _pymizu._test_fail("short-rewrite")
        with pytest.raises(pymizu.MizuError, match="runner write mismatch"):
            h._submit_runner(runner, timeout=0)
        assert _pymizu._test_fail_hits("short-rewrite") == before + 1
        assert h.dump()["tasks"] == []
        task = h.submit(_pymizu._task_frame(abs, (-1,), {}), timeout=0)
        assert task is not None
        task.cancel()
    finally:
        if worker is not None:
            worker.leave()
        h.destroy()
