"""Compact task and map-result writer capacity canaries."""

import threading
from functools import partial

import numpy as np
import pytest
from tests.helpers import batch_result, chan_pair, echo, raw_pool

import pymizu
from pymizu import _pymizu

pytestmark = pytest.mark.skipif(
    not hasattr(_pymizu, "_test_task_frame_fill"),
    reason="requires MIZU_TEST_HOOKS",
)


def check_canaries(fill, *args):
    rc, size = fill(*args, 0)
    assert rc == -1
    assert size > 0
    assert fill(*args, size) == (0, size)
    assert fill(*args, size - 1) == (-1, size)


@pytest.mark.parametrize("fn", [pow, partial(pow, 2)])
def test_task_frame_fill_capacity_canaries(fn):
    h = raw_pool()
    try:
        frame = _pymizu._task_frame(fn, (2, "canary", b"x"), {"flag": True})
        check_canaries(_pymizu._test_task_frame_fill, h, frame)
    finally:
        h.destroy()


@pytest.mark.parametrize("big", [False, True], ids=["inline", "shared"])
def test_leaf_stream_fill_capacity_canaries(big):
    n = _pymizu.MIZU_ZC_FLOOR if big else 6
    args = (
        np.zeros((2, n), dtype=np.int16),
        np.arange(4.0),
        [b"x", np.float64(1)],
    )
    h = raw_pool()
    try:
        frame = _pymizu._task_frame(echo, args, {"k": np.float32([[1.5]])})
        check_canaries(_pymizu._test_task_frame_fill, h, frame)
    finally:
        h.destroy()


def test_container_underwrite_is_unpublished():
    torch = pytest.importorskip("torch")
    h, p = chan_pair()
    try:
        for n in (3, _pymizu.MIZU_ZC_FLOOR):
            x = {"t": torch.ones(n), "s": "x" * 600}
            _pymizu._test_fail("short-rewrite")
            with pytest.raises(
                pymizu.MizuError, match="container write mismatch"
            ):
                h.send(x)
            assert p.recv(timeout=0) is pymizu.TIMEOUT
            assert h.send(x) is None
            out = p.recv(timeout=5)
            assert torch.equal(out["t"], x["t"]) and out["s"] == x["s"]
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.parametrize("long", [False, True], ids=["slot", "entry"])
def test_shared_region_underwrite_and_failed_write_leave_nothing(long):
    n = _pymizu.MIZU_ZC_FLOOR
    args = (np.ones((2, n), dtype=np.int16), "p" * (5000 if long else 1))
    frame = _pymizu._task_frame(echo, args, {})
    h, p = chan_pair()
    try:
        _pymizu._test_fail("short-rewrite")
        with pytest.raises(
            pymizu.MizuError, match="task frame write mismatch"
        ):
            h.send(frame)
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        # a write that fails with the region checked out: the task pickles
        before = _pymizu._pickle_dump_count()
        _pymizu._test_fail("region-write")
        assert h.send(frame) is None
        assert _pymizu._pickle_dump_count() == before + 1
        _, got, _ = p.recv(timeout=5)
        assert np.array_equal(got[0], args[0]) and got[1] == args[1]
        assert _pymizu._tensor_ref(got[0]) is None
        assert h.send(frame) is None
        assert _pymizu._pickle_dump_count() == before + 1
        _, got, _ = p.recv(timeout=5)
        ident = _pymizu._tensor_ref(got[0])
        assert ident.endswith("[2]" if long else "[1]")
        assert np.array_equal(got[0], args[0])
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.parametrize(
    "frame",
    [
        _pymizu._batch_result([1.0, 2.0, 3.0]),
        _pymizu._batch_result([1, 2, 3]),
        _pymizu._batch_result([1 + 2j, 3 + 4j]),
        _pymizu._batch_result([(1, 2), (3, 4)]),
        _pymizu._batch_result([[1, 2], [3, 4]]),
        _pymizu._batch_result([np.int32(1), np.int32(2)]),
        _pymizu._batch_result([np.uint8(1), np.uint8(2)]),
        _pymizu._batch_result(["pickled", None]),
        _pymizu._map_result([(0, 2)], [[1, 2]]),
        _pymizu._map_result([(0, 1)], [["pickled"]]),
    ],
)
def test_mapres_fill_capacity_canaries(frame):
    check_canaries(_pymizu._test_mapres_fill, frame)


class GrowEarlierBatch:
    def __init__(self, batch):
        self.batch = batch

    def __reduce__(self):
        self.batch.append(3.0)
        return int, (1,)


def test_mapres_later_pickle_cannot_overwrite_an_earlier_batch():
    early = [1.0]
    frame = _pymizu._map_result(
        [(0, 1), (1, 2)], [early, [GrowEarlierBatch(early)]]
    )
    rc, size = _pymizu._test_mapres_fill(frame, 0)
    assert rc == -1
    assert size > 0
    assert early == [1.0, 3.0]


@pytest.mark.parametrize(
    "payload", [b"x", b"x" * 2000], ids=["inline", "spill"]
)
def test_task_underwrite_is_unpublished_and_next_submit_succeeds(payload):
    h = raw_pool()
    try:
        frame = _pymizu._task_frame(abs, (payload,), {})
        before = _pymizu._test_fail_hits("short-rewrite")
        _pymizu._test_fail("short-rewrite")
        with pytest.raises(
            pymizu.MizuError, match="task frame write mismatch"
        ):
            h.submit(frame, timeout=0)
        assert _pymizu._test_fail_hits("short-rewrite") == before + 1
        assert h.dump()["tasks"] == []
        task = h.submit(frame, timeout=0)
        assert task is not None
        task.cancel()
    finally:
        h.destroy()


@pytest.mark.parametrize("n", [2, 2000], ids=["inline", "spill"])
def test_mapres_underwrite_fails_result_and_next_task_succeeds(n):
    h = raw_pool()
    worker = _pymizu._pool_worker_join(h.token, 0)
    pool = pymizu.Pool._wrap(h)
    loop = None
    try:
        task = pool.submit(batch_result, [float(i) for i in range(n)])
        before = _pymizu._test_fail_hits("short-rewrite")
        _pymizu._test_fail("short-rewrite")
        loop = threading.Thread(
            target=lambda: (worker.run(), worker.leave()), daemon=True
        )
        loop.start()
        with pytest.raises(
            pymizu.TaskError, match="map result write mismatch"
        ):
            task.collect(timeout=10)
        assert _pymizu._test_fail_hits("short-rewrite") == before + 1
        assert pool.submit(batch_result, [3.0]).collect(timeout=10) == [3.0]
    finally:
        pool.stop()
        if loop is not None:
            loop.join(timeout=10)
        worker.destroy()
        h.destroy()


@pytest.mark.parametrize(
    "kind", ["bufref", "frameref", "named", "spilled-named"]
)
def test_reference_underwrite_is_unpublished_and_next_submit_succeeds(kind):
    if kind == "bufref":
        value = np.arange(40_000, dtype=np.float64)
    else:
        value = _pymizu._frame_rebuild(
            ["i"], [("i", list(range(20_000)))], None
        )
    if kind in {"named", "spilled-named"}:
        ch, peer = chan_pair()
        try:
            assert ch.send(value) is None
            value = peer.recv(timeout=5)
        finally:
            peer.destroy()
            ch.destroy()
    args = (value, "p" * 100_000) if kind == "spilled-named" else (value,)
    frame = _pymizu._task_frame(echo, args, {})
    h = raw_pool()
    try:
        before = _pymizu._test_fail_hits("short-rewrite")
        _pymizu._test_fail("short-rewrite")
        with pytest.raises(
            pymizu.MizuError, match="task frame write mismatch"
        ):
            h.submit(frame, timeout=0)
        assert _pymizu._test_fail_hits("short-rewrite") == before + 1
        assert h.dump()["tasks"] == []
        task = h.submit(frame, timeout=0)
        assert task is not None
        task.cancel()
    finally:
        h.destroy()


def test_inline_bufref_publishes_only_bytes_written():
    h = raw_pool()
    try:
        worker = _pymizu._pool_worker_join(h.token, 0)
        loop = threading.Thread(
            target=lambda: (worker.run(), worker.leave()), daemon=True
        )
        loop.start()
        pool = pymizu.Pool._wrap(h)
        values = np.arange(40_000, dtype=np.float64)
        assert pool.submit(len, values).collect(timeout=10) == len(values)
        pool.stop()
        loop.join(timeout=10)
        worker.destroy()
    finally:
        h.destroy()
