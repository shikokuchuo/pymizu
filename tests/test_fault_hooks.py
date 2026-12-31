"""Deterministic C fault-injection seams (MIZU_TEST_HOOKS builds only)."""

import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from tests.helpers import (
    ReduceOnce,
    chan_pair,
    foreign_pair,
    raw_pool,
    wait_until,
)

import pymizu
from pymizu import _pymizu

pytestmark = pytest.mark.skipif(
    not hasattr(_pymizu, "_test_fail"), reason="requires MIZU_TEST_HOOKS"
)


def new_pool():
    return raw_pool()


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


def test_frame_input_wrap_failure_ends_the_creator():
    n = _pymizu.MIZU_ZC_FLOOR // 8 + 1
    f = _pymizu._frame_rebuild(["g"], [("g", [0.5] * n)], None)
    live = _pymizu._frame_inputs_live()
    before = _pymizu._test_fail_hits("frame-cols")
    _pymizu._test_fail("frame-cols")
    with pytest.raises(MemoryError):
        _pymizu._frame_input(f, 0)
    assert _pymizu._test_fail_hits("frame-cols") == before + 1
    assert _pymizu._frame_inputs_live() == live
    root = _pymizu._frame_input(f, 0)
    assert _pymizu._frame_debug(root)["creator"]
    name = _pymizu._frame_debug(root)["region"][0]
    assert _pymizu._frame_inputs_live() == live + 1
    del root
    assert _pymizu._frame_inputs_live() == live
    assert os.name == "nt" or _pymizu._region_zc(name) is None


def test_frame_string_int32_geometry_checks():
    def state(value):
        return ["s"], [("s", [value])], None

    before = _pymizu._test_fail_hits("frame-i32-limit")
    good = _pymizu._frame_rebuild(*state("abc"))
    bad = _pymizu._frame_rebuild(*state("abcd"))
    for call in (
        lambda: _pymizu._frame_rebuild(*state("abc")),
        good.__reduce__,
    ):
        _pymizu._test_fail("frame-i32-limit")
        call()
    for call in (
        lambda: _pymizu._frame_rebuild(*state("abcd")),
        bad.__reduce__,
    ):
        _pymizu._test_fail("frame-i32-limit")
        with pytest.raises(
            OverflowError, match="string data exceeds the int32"
        ):
            call()
    assert _pymizu._test_fail_hits("frame-i32-limit") == before + 4


def test_frame_string_cumulative_int32_geometry_check():
    before = _pymizu._test_fail_hits("frame-i32-cumulative")
    for values in (["ab", "c"], ["ab", "cd"]):
        frame = _pymizu._frame_rebuild(["s"], [("s", values)], None)
        calls = (
            lambda values=values: _pymizu._frame_rebuild(
                ["s"], [("s", values)], None
            ),
            frame.__reduce__,
        )
        for call in calls:
            _pymizu._test_fail("frame-i32-cumulative")
            if values == ["ab", "c"]:
                call()
            else:
                with pytest.raises(OverflowError, match="string data exceeds"):
                    call()
    values = ["ab", "cd"] + ["x"] * 300000
    frame = _pymizu._frame_rebuild(["s"], [("s", values)], None)
    root = _pymizu._frame_input(frame, 0)
    assert _pymizu._frame_debug(root)["region"] is not None
    _pymizu._test_fail("frame-i32-cumulative")
    with pytest.raises(OverflowError, match="string data exceeds"):
        root.__reduce__()
    assert _pymizu._test_fail_hits("frame-i32-cumulative") == before + 5


def test_frame_factor_level_int32_geometry_checks():
    def listed(value):
        return ["d"], [("d", [0], [value])], None

    def packed(value):
        return ["d"], [("d", bytes(4), [value])], None

    before = _pymizu._test_fail_hits("frame-i32-limit")
    good = _pymizu._frame_rebuild(*listed("abc"))
    bad = _pymizu._frame_rebuild(*listed("abcd"))
    for call in (
        lambda: _pymizu._frame_rebuild(*listed("abc")),
        lambda: _pymizu._frame_rebuild(*packed("abc")),
        good.__reduce__,
    ):
        _pymizu._test_fail("frame-i32-limit")
        call()
    for call in (
        lambda: _pymizu._frame_rebuild(*listed("abcd")),
        lambda: _pymizu._frame_rebuild(*packed("abcd")),
        bad.__reduce__,
    ):
        _pymizu._test_fail("frame-i32-limit")
        with pytest.raises(
            OverflowError, match="factor-level data exceeds the int32"
        ):
            call()
    assert _pymizu._test_fail_hits("frame-i32-limit") == before + 6


def test_frame_factor_cumulative_int32_geometry_check():
    before = _pymizu._test_fail_hits("frame-i32-cumulative")
    for levels in (["ab", "c"], ["ab", "cd"]):
        frame = _pymizu._frame_rebuild(["d"], [("d", [0, 1], levels)], None)
        calls = (
            lambda levels=levels: _pymizu._frame_rebuild(
                ["d"], [("d", [0, 1], levels)], None
            ),
            lambda levels=levels: _pymizu._frame_rebuild(
                ["d"], [("d", bytes(8), levels)], None
            ),
            frame.__reduce__,
        )
        for call in calls:
            _pymizu._test_fail("frame-i32-cumulative")
            if levels == ["ab", "c"]:
                call()
            else:
                with pytest.raises(
                    OverflowError, match="factor-level data exceeds"
                ):
                    call()
    assert _pymizu._test_fail_hits("frame-i32-cumulative") == before + 6


def test_assert_expression_evaluates_only_in_debug_builds():
    expected = 1 if os.environ.get("PYMIZU_DEBUG") == "1" else 0
    assert _pymizu._test_assert_no_eval() == expected


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="intentional abort triggers a macOS crash notification",
)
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


def test_core_spill_failure_is_unpublished_and_next_submit_succeeds():
    h = new_pool()
    try:
        frame = _pymizu._task_frame(abs, (b"x" * 2000,), {})
        before = _pymizu._test_fail_hits("stage-bytes-spill")
        _pymizu._test_fail("stage-bytes-spill")
        with pytest.raises(
            pymizu.MizuError, match="injected byte-stream spill"
        ):
            h.submit(frame, timeout=0)
        assert _pymizu._test_fail_hits("stage-bytes-spill") == before + 1
        assert h.dump()["tasks"] == []
        task = h.submit(frame, timeout=0)
        assert task is not None
        task.cancel()
    finally:
        h.destroy()


def test_core_spill_failure_is_unpublished_and_next_send_succeeds():
    h, p = foreign_pair()
    value = list(range(40_000))
    try:
        before = _pymizu._test_fail_hits("stage-bytes-spill")
        _pymizu._test_fail("stage-bytes-spill")
        with pytest.raises(
            pymizu.MizuError, match="injected byte-stream spill"
        ):
            h.send(value)
        assert _pymizu._test_fail_hits("stage-bytes-spill") == before + 1
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        assert h.send(value) is None
        assert p.recv(timeout=5) == value
    finally:
        p.destroy()
        h.destroy()


def test_bundle_spill_failure_is_unpublished_with_one_dump():
    host, peer = chan_pair()
    ReduceOnce.reduce_calls = 0
    value = ReduceOnce(bytes(range(256)) * 512)
    try:
        before = _pymizu._test_fail_hits("stage-bytes-spill")
        _pymizu._test_fail("stage-bytes-spill")
        with pytest.raises(
            pymizu.MizuError, match="injected byte-stream spill"
        ):
            host.send(value)
        assert _pymizu._test_fail_hits("stage-bytes-spill") == before + 1
        assert ReduceOnce.reduce_calls == 1
        assert peer.recv(timeout=0) is pymizu.TIMEOUT
        host.send(value)
        out = peer.recv(timeout=5)
        assert out.data == value.data
        assert ReduceOnce.reduce_calls == 2
    finally:
        host.destroy()
        peer.destroy()


def test_reservation_alignment_overflow_is_unpublished_and_recovers():
    h, p = foreign_pair()
    value = list(range(400))
    try:
        before = _pymizu._test_fail_hits("stage-alignment")
        _pymizu._test_fail("stage-alignment")
        with pytest.raises(
            OverflowError, match="reservation alignment overflow"
        ):
            h.send(value)
        assert _pymizu._test_fail_hits("stage-alignment") == before + 1
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        assert h.send(value) is None
        assert p.recv(timeout=5) == value
    finally:
        p.destroy()
        h.destroy()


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


@pytest.mark.parametrize("site", ["codec-walk-decline", "codec-short-fill"])
def test_codec_fill_failure_is_unpublished_and_next_send_succeeds(site):
    host, peer = chan_pair()
    value = list(range(40))
    try:
        before = _pymizu._test_fail_hits(site)
        _pymizu._test_fail(site)
        with pytest.raises(pymizu.MizuError, match="codec write mismatch"):
            host.send(value)
        assert _pymizu._test_fail_hits(site) == before + 1
        assert peer.recv(timeout=0) is pymizu.TIMEOUT
        assert host.send(value) is None
        assert peer.recv(timeout=1) == value
    finally:
        host.destroy()
        peer.destroy()


def test_codec_fill_capacity_canaries():
    value = ["canary", tuple(range(4)), b"xy"]
    size = len(_pymizu._codec_stream(value))
    assert _pymizu._test_codec_fill(value, size) == 0
    assert _pymizu._test_codec_fill(value, size - 1) == -1
    assert _pymizu._test_codec_fill(value, 0) == -1


def test_numpy_buffer_fill_checks_exact_capacity():
    buf = bytearray(4)
    assert _pymizu._test_ix_np_fill(buf, 4) is None
    with pytest.raises(BufferError, match="buffer size mismatch"):
        _pymizu._test_ix_np_fill(buf, 5)


def test_missing_frame_exception_has_a_defined_fallback():
    with pytest.raises(pymizu.MizuError, match="Frame.from_arrow: a failure"):
        _pymizu._test_fc_err_reraise()


@pytest.mark.parametrize(
    "case", ["multi_batch", "no_remote_cap", "no_matches"]
)
def test_provenance_skips_unusable_matching_and_empty_release(case):
    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    n = 20_003
    vals = [f"s{k % 100}" for k in range(n)]
    h1, p1 = foreign_pair(caps=23)
    h2, p2 = foreign_pair(caps=7 if case == "no_remote_cap" else 23)
    try:
        h1.send(
            pa.table(
                {"i": pa.array(range(n), type=pa.int32()), "s": pa.array(vals)}
            )
        )
        imported = pl.DataFrame(p1.recv(10))
        if case == "multi_batch":
            split = n // 2
            outgoing = pa.table(
                {
                    "i": pa.chunked_array(
                        [
                            pa.array(range(split), type=pa.int32()),
                            pa.array(range(split, n), type=pa.int32()),
                        ]
                    ),
                    "s": pa.chunked_array([vals[:split], vals[split:]]),
                }
            )
        elif case == "no_matches":
            outgoing = imported.rename({"i": "j", "s": "t"})
        else:
            outgoing = imported.with_columns((pl.col("i") * 2).alias("i"))
        matches = _pymizu._test_fail_hits("pv-match-cols")
        releases = _pymizu._test_fail_hits("pv-hits-release")
        h2.send(outgoing)
        got = p2.recv(10)
        assert _pymizu._test_fail_hits("pv-match-cols") == matches + (
            case == "no_matches"
        )
        assert _pymizu._test_fail_hits("pv-hits-release") == releases
        d = got.to_dict()
        if case == "no_matches":
            assert d["t"] == vals
            assert d["j"][1:4].tolist() == [1, 2, 3]
        else:
            assert d["s"] == vals
            assert d["i"][1:4].tolist() == (
                [2, 4, 6] if case == "no_remote_cap" else [1, 2, 3]
            )
    finally:
        p2.destroy()
        h2.destroy()
        p1.destroy()
        h1.destroy()


@pytest.mark.parametrize("burst", [False, True], ids=["batch", "burst"])
@pytest.mark.parametrize("prefix", [[], ["first"]], ids=["empty", "partial"])
def test_nonblocking_recv_admits_arrival_after_availability_probe(
    burst, prefix
):
    host, peer = chan_pair()
    receiver = None
    armed = False
    try:
        for value in prefix:
            peer.send(value)
        before = _pymizu._test_fail_hits("recv-avail")
        _pymizu._test_fail("recv-avail")
        armed = True
        result = []

        def receive():
            try:
                if burst:
                    result.append(host._h._recv_burst(8))
                else:
                    result.append(host._h.recv_batch(8, timeout=0))
            except BaseException as exc:
                result.append(exc)

        receiver = threading.Thread(target=receive)
        receiver.start()
        wait_until(
            lambda: _pymizu._test_fail_hits("recv-avail") == before + 1,
            message="receive did not reach the availability gate",
        )
        peer.send("late")
        _pymizu._test_pv_release()
        armed = False
        receiver.join(10)
        assert not receiver.is_alive()
        assert result == [prefix if prefix else ["late"]]
        if prefix:
            if burst:
                assert host._h._recv_burst(8) == ["late"]
            else:
                assert host._h.recv_batch(8, timeout=0) == ["late"]
    finally:
        if armed:
            _pymizu._test_pv_release()
        if receiver is not None:
            receiver.join(10)
        host.destroy()
        peer.destroy()


def test_provenance_unregister_during_remote_write_defers_teardown():
    import gc
    import threading
    import time

    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    n = 20_003
    vals = [f"s{k % 100}" for k in range(n)]
    other = [f"t{k % 100}" for k in range(n)]
    h1, p1 = foreign_pair(caps=23)
    h2, p2 = foreign_pair(caps=23)
    sender = None
    armed = False
    try:
        h1.send(
            pa.table(
                {
                    "i": pa.array(range(n), type=pa.int32()),
                    "s": pa.array(vals),
                    "t": pa.array(other),
                }
            )
        )
        f = p1.recv(10)
        src = f.to_dict()["i"].base
        rc0 = src.refcount
        imported = pl.DataFrame(f)
        outgoing = imported.with_columns((pl.col("i") * 2).alias("i"))
        before = _pymizu._test_fail_hits("pv-stage-gate")
        deferred = _pymizu._test_fail_hits("pv-unregister-defer")
        destroyed = _pymizu._test_fail_hits("pv-last-hit-destroy")
        _pymizu._test_fail("pv-stage-gate")
        armed = True
        result = []

        def send():
            try:
                result.append(h2.send(outgoing))
            except BaseException as exc:
                result.append(exc)

        sender = threading.Thread(target=send)
        sender.start()
        deadline = time.monotonic() + 10
        while _pymizu._test_fail_hits("pv-stage-gate") == before:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        del imported
        gc.collect()
        assert _pymizu._test_fail_hits("pv-unregister-defer") == deferred + 1
        _pymizu._test_pv_release()
        armed = False
        sender.join(10)
        assert not sender.is_alive()
        assert result == [None]
        assert _pymizu._test_fail_hits("pv-last-hit-destroy") == destroyed + 1
        got = p2.recv(10)
        assert got.to_dict()["s"] == vals
        assert got.to_dict()["t"] == other
        assert got.to_dict()["i"][1:4].tolist() == [2, 4, 6]
        assert src.refcount == rc0 + 1
        assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD
        del got
        gc.collect()
        assert src.refcount == rc0
    finally:
        if armed:
            _pymizu._test_pv_release()
        if sender is not None:
            sender.join(10)
        p2.destroy()
        h2.destroy()
        p1.destroy()
        h1.destroy()


def test_tensor_write_upgrade_failure_leaves_the_region_balanced():
    h, p = chan_pair()
    try:
        n = _pymizu.MIZU_ZC_FLOOR // 4 + 1
        frame = _pymizu._task_frame(
            len, (np.zeros((2, n), dtype=np.float32),), {}
        )
        assert h.send(frame) is None
        _, args, _ = p.recv(timeout=10)
        ident = _pymizu._tensor_ref(args[0])
        name = ident.split("[")[0]
        raw = ident.encode()
        ref = b"s\x08\x00\x00\x00builtinss\x03\x00\x00\x00len"
        stream = (
            b"Pk\x00"
            + ref
            + b"t\x01\x00\x00\x00R"
            + bytes([0, len(raw)])
            + raw
            + b"d\x00\x00\x00\x00"
        )
        count = _pymizu._region_zc(name)
        live = _pymizu._tensor_live()
        before = _pymizu._test_fail_hits("view-protect")
        # a fresh mapping of a list-layout region has a read-only tail
        _pymizu._test_fail("view-protect")
        with pytest.raises(pymizu.MizuError, match="writable"):
            _pymizu._read_stream(stream)
        assert _pymizu._test_fail_hits("view-protect") == before + 1
        assert _pymizu._region_zc(name) == count
        assert _pymizu._tensor_live() == live
        again = _pymizu._read_stream(stream)[1][0]
        assert again.shape == (2, n)
        again[0, 0] = 1.0
        assert args[0][0, 0] == 1.0
    finally:
        p.destroy()
        h.destroy()
