"""The layout leaf emitters' byte pins (no peer): an MIZH body equals
the 'I' writer's vector body for the same value, an attrs blob equals
the 'I' writer's dict portion, an MIZS block carries the string bytes —
value-exactness by construction, pinned here."""

import os
import pathlib
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from tests.ix_notation import IX_ATTR_TAG, IX_HDR, IX_VEC_HDR

import pymizu
from pymizu import _pymizu

leaf = _pymizu._layout_leaf
write = _pymizu._write_stream

CAPS_R_LAYOUT = (
    _pymizu.MIZU_CAP_MIZS
    | _pymizu.MIZU_CAP_ATTRS
    | _pymizu.MIZU_CAP_MIZL
    | _pymizu.MIZU_CAP_TASKREF
    | _pymizu.MIZU_CAP_MIZL_REF
)


def foreign_pair(caps=CAPS_R_LAYOUT):
    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(h.token, _ident=(_pymizu.MIZU_LANG_R, caps))
    p.ready_set()
    assert h.ready_wait(10)
    return h, p


def stream_body_blob(s, body_bytes):
    body_off = IX_HDR + IX_ATTR_TAG + IX_VEC_HDR
    body_end = body_off + body_bytes
    return s[body_off:body_end], s[:IX_HDR] + s[body_end:]


def region_owner(value):
    while not hasattr(value, "refcount"):
        value = value.base
    return value


def test_mizs_leaf_block():
    body, blob = leaf(["a", "bc"])
    assert blob == b""
    # the geometry tail is the packed UTF-8 bytes
    assert body.endswith(b"abc")
    _, blob = leaf([None, "x"])
    assert blob == b""
    body2, _ = leaf([None, "x"])
    # a None clears its validity bit; the str bytes are "x"
    assert body2.endswith(b"x")
    assert len(body2) % 64 == 0 or len(body2) > 0


def test_mizh_leaf_identity_1d():
    x = np.arange(6, dtype=np.int32)
    body, blob = leaf(x)
    assert body == x.tobytes()
    assert blob == b""
    assert leaf(x)[0] == write(x)[IX_HDR + IX_VEC_HDR :]


def test_mizh_leaf_dim_c_order():
    m = np.arange(6, dtype=np.int32).reshape(2, 3)
    body, blob = leaf(m)
    assert body == m.tobytes(order="F")
    want_body, want_blob = stream_body_blob(write(m), 24)
    assert body == want_body
    assert blob == want_blob


def test_mizh_leaf_dim_f_order():
    m = np.asfortranarray(np.arange(6, dtype=np.float64).reshape(2, 3))
    body, blob = leaf(m)
    assert body == m.tobytes(order="F")
    _, want_blob = stream_body_blob(write(m), 48)
    assert blob == want_blob


def test_mizh_leaf_dim_strided():
    m = np.arange(12, dtype=np.int32).reshape(3, 4)[:, ::-1]
    body, blob = leaf(m)
    assert body == m.tobytes(order="F")
    _, want_blob = stream_body_blob(write(m), 48)
    assert blob == want_blob


def test_mizh_leaf_dim_3d():
    m = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    body, blob = leaf(m)
    assert body == m.tobytes(order="F")
    want_body, want_blob = stream_body_blob(write(m), 192)
    assert body == want_body
    assert blob == want_blob


def test_mizh_leaf_int64_dim():
    m = np.arange(6, dtype=np.int64).reshape(2, 3)
    body, blob = leaf(m)
    assert body == m.tobytes(order="F")
    _, want_blob = stream_body_blob(write(m), 48)
    assert blob == want_blob


def test_mizh_leaf_date():
    d = np.array(["2022-03-21", "2022-03-22"], dtype="datetime64[D]")
    body, blob = leaf(d)
    want_body, want_blob = stream_body_blob(write(d), 16)
    assert body == want_body
    assert blob == want_blob


def test_mizh_leaf_posixct_nat():
    p = np.array([1700000000, "NaT"], dtype="datetime64[s]")
    body, blob = leaf(p)
    want_body, want_blob = stream_body_blob(write(p), 16)
    assert body == want_body
    assert blob == want_blob
    # NaT lands as the NA_real_ payload
    assert body[8:] == bytes.fromhex("a20700000000f07f")


def test_mizh_leaf_difftime():
    t = np.array([90, 135], dtype="timedelta64[s]")
    body, blob = leaf(t)
    want_body, want_blob = stream_body_blob(write(t), 16)
    assert body == want_body
    assert blob == want_blob


def test_mizh_leaf_declines():
    # a conversion dtype (uint64), a non-str list, a calendar-unit
    # temporal, a 0-d buffer
    assert leaf(np.array([1, 2], dtype=np.uint64)) is None
    assert leaf([1, 2]) is None
    assert leaf(np.array(["2022"], dtype="datetime64[Y]")) is None
    assert leaf(np.array(5, dtype=np.int32)) is None


def test_mizh_leaf_temporal_scalars():
    # numpy temporal scalars stage as 1-element leaves
    body, blob = leaf(np.datetime64("2022-03-21", "D"))
    assert len(body) == 8
    body, blob = leaf(np.timedelta64(90, "s"))
    assert len(body) == 8


BIG_INTS_N = max(20000, _pymizu.MIZU_ZC_FLOOR // 4 + 1)


def big_ints(n=BIG_INTS_N):
    return list(range(n))


def test_top_level_scalars():
    # the foreign fast gate: top-level exact scalars stage as the 'I'
    # header + scalar tag directly, the pymizu_ix_stage bytes without
    # the walk; -(2**63) reads back as None — the NA sentinel mapping
    # (the crosslang suite pins the R side reading NA_integer64_)
    h, p = foreign_pair()
    try:
        for x in (True, False, 1, 2**40, 2.5, 1 + 2j):
            assert h.send(x) is None
            got = p.recv(5)
            assert got == x and type(got) is type(x)
        assert h.send(-(2**63)) is None
        assert p.recv(5) is None
        with pytest.raises(pymizu.DeclinedError, match="int64"):
            h.send(2**90)
    finally:
        p.destroy()
        h.destroy()


def test_mizl_tree_roundtrip():
    # a nested tree crosses as one MIZL region: string leaves wrap as
    # views, scalars read as the 'I' codec's values
    h, p = foreign_pair()
    try:
        x = {"a": big_ints(), "b": ["x", "y", None, ""], "c": {"d": 1.5}}
        assert h.send(x) is None
        got = p.recv(5)
        assert type(got) is dict
        assert [v.item() for v in got["a"][:3]] == [0, 1, 2]
        assert got["b"].to_list() == ["x", "y", None, ""]
        assert got["c"]["d"].item() == 1.5
        assert type(got["b"]).__name__ == "_ShmStrView"
    finally:
        p.destroy()
        h.destroy()


def test_mizh_bytes_region_tier():
    h, p = foreign_pair()
    try:
        payload = b"x" * (_pymizu.MIZU_ZC_FLOOR_RAW + 1)
        assert h.send(payload) is None
        got = p.recv(5)
        assert np.array_equal(
            np.asarray(got), np.frombuffer(payload, dtype=np.uint8)
        )
        assert region_owner(got).refcount >= 1
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.parametrize("kind", ["mizs", "mizh", "mizl"])
def test_layout_root_recycles_region_with_garbage_header(kind):
    h, p = foreign_pair()
    garbage = "x" * 400000
    try:
        assert h.send(garbage) is None
        assert p.recv(5) == garbage
        if kind == "mizs":
            value = [f"item-{i}-{'x' * 20}" for i in range(10000)]
        elif kind == "mizh":
            value = np.arange(40000, dtype=np.float64).reshape(200, 200)
        else:
            value = {
                "payload": b"x" * 320000,
                "strings": ["x", "y"],
                "nested": {"s": ["z"]},
            }
        assert h.send(value) is None
        got = p.recv(10)
        if kind == "mizs":
            assert got.to_list() == value
            owner = got
        elif kind == "mizh":
            assert np.array_equal(np.asarray(got), value)
            owner = got
            while not hasattr(owner, "refcount"):
                owner = owner.base
        else:
            assert np.array_equal(
                np.asarray(got["payload"]),
                np.frombuffer(value["payload"], dtype=np.uint8),
            )
            assert got["strings"].to_list() == ["x", "y"]
            assert got["nested"]["s"].to_list() == ["z"]
            owner = got["strings"]
        assert owner.flags == 0
    finally:
        p.destroy()
        h.destroy()


def test_mizl_tree_scalar_wire_types():
    # int32-range ints land INT, wider INT64; -2^63 keeps its int64 value
    # here (R reads the sentinel as NA_integer64_ — the crosslang pin)
    h, p = foreign_pair()
    try:
        assert h.send([2**40, -(2**31), 5, -(2**63)] + big_ints()) is None
        got = p.recv(5)
        assert got[0].item() == 2**40
        assert got[1].item() == -(2**31)
        assert got[2].item() == 5
        assert got[3].item() == -(2**63)
    finally:
        p.destroy()
        h.destroy()


def test_mizl_tree_buffer_and_temporal_leaves():
    h, p = foreign_pair()
    try:
        m = np.arange(200000, dtype=np.float64).reshape(400, 500)
        d = np.arange(
            np.datetime64(1700000000, "s"), np.datetime64(1700100000, "s")
        )
        assert h.send([m, d, "tail"]) is None
        got = p.recv(5)
        assert np.array_equal(np.asarray(got[0]), m)
        assert np.asarray(got[0]).shape == (400, 500)
        assert np.asarray(got[1])[0] == np.datetime64(1700000000, "s")
        assert got[2].to_list() == ["tail"]
        assert region_owner(got[0]).refcount >= 1
    finally:
        p.destroy()
        h.destroy()


def test_mizl_tree_vetoes():
    h, p = foreign_pair()
    try:
        # a None outside a string list vetoes: the whole tree takes 'I'
        assert h.send([True, None] + big_ints()) is None
        got = p.recv(5)
        assert got[:2] == [True, None]
        # a conversion dtype vetoes (conversion stays 'I'-only)
        assert h.send([np.arange(200000, dtype=np.uint64)]) is None
        got = p.recv(5)
        assert isinstance(got[0], np.ndarray)
        # a tree-borrowed leaf view (a local leaf's element, loan != NULL)
        # never names its region: the tree stages, the leaf by value
        assert h.send({"k": big_ints()}) is None
        tree = p.recv(5)
        borrowed = tree["k"]
        assert not _pymizu._view_check(borrowed)
        assert h.send([borrowed, 1] + big_ints()) is None
        got = p.recv(5)
        assert not _pymizu._view_check(got[0])
        assert np.array_equal(np.asarray(got[0]), np.asarray(borrowed))
        # a past-int64 int has no home in either tier: DeclinedError
        import pytest

        with pytest.raises(pymizu.DeclinedError, match="int64"):
            h.send([2**90] + big_ints())
        with pytest.raises(pymizu.DeclinedError, match="non-str dict key"):
            h.send({1: big_ints()})
        # a lone-surrogate str has no home in either tier
        with pytest.raises(pymizu.DeclinedError, match="UTF-8"):
            h.send(["\ud800"] + big_ints())
        # a lone-surrogate dict key vetoes the layout walk the same way
        with pytest.raises(pymizu.DeclinedError, match="dict key"):
            h.send({"\ud800": big_ints()})
    finally:
        p.destroy()
        h.destroy()


def test_temporal_nd_declines():
    # a datetime64 array past 1-D: the layout leaf's counts refuse it
    # (nd > 1), the 'I' writer declines too — DeclinedError, and the
    # failed stage leaves the channel consistent
    import pytest

    h, p = foreign_pair()
    try:
        with pytest.raises(pymizu.DeclinedError, match="past 1-D"):
            h.send(np.full((200, 200), np.datetime64("2020-01-01")))
        assert h.send({"k": [1, 2, 3]}) is None
        assert p.recv(5) == {"k": [1, 2, 3]}
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="PEP 688 __buffer__ is CPython 3.12+"
)
def test_mizl_tree_write_pass_leaf_failure():
    # a PEP 688 exporter whose __buffer__ fails on the write pass (the
    # size pass's probe and classify succeeded): the committed layout
    # write raises, it never degrades to a partial region — and the
    # failed stage leaves the channel consistent
    import pytest
    from tests.helpers import BufferFailAfterFirst

    h, p = foreign_pair()
    try:
        tree = [
            np.arange(40000, dtype=np.float64),
            BufferFailAfterFirst(np.arange(3, dtype=np.float64), fail_after=3),
        ]
        with pytest.raises(pymizu.MizuError, match="no longer eligible"):
            h.send(tree)
        assert h.send({"k": [1, 2, 3]}) is None
        assert p.recv(5) == {"k": [1, 2, 3]}
    finally:
        p.destroy()
        h.destroy()


def test_mizl_tree_remote_leaves():
    # a re-sendable view nested in a tree crosses as a remote leaf
    # (directory tag 33): REFHELD set, the resolve one counted add.
    # Each scenario is its own pair: a received view held across two
    # region sends trips the Linux-only churn fallback (a spill miss
    # with lent regions outstanding declines the layout tiers), so no
    # pair makes a third region send.
    h, p = foreign_pair()
    try:
        assert h.send(np.arange(200000, dtype=np.float64)) is None
        view = p.recv(5)
        assert _pymizu._view_check(view)
        assert h.send([view, 1] + big_ints()) is None
        rc = view.base.refcount
        got = p.recv(5)
        assert _pymizu._view_check(got[0])
        assert got[0].base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD  # REFHELD
        assert view.base.refcount == rc + 1
        assert np.array_equal(np.asarray(got[0]), np.asarray(view))
        # a resolved remote leaf is itself a re-sendable view (a chained
        # send is impossible by design on Linux: churn never clears
        # while the referenced view stays outstanding)
    finally:
        p.destroy()
        h.destroy()
    h, p = foreign_pair()
    try:
        assert h.send(["x", "y"] * 10000) is None
        sview = p.recv(5)
        assert h.send({"s": sview, "v": big_ints()}) is None
        got = p.recv(5)
        assert _pymizu._view_check(got["s"])
        assert got["s"].flags & _pymizu.MIZU_ZC_FLAG_REFHELD
        assert got["s"].to_list()[:4] == ["x", "y", "x", "y"]
    finally:
        p.destroy()
        h.destroy()
    # nested a level down (the child node's own validity tail)
    h, p = foreign_pair()
    try:
        assert h.send(np.arange(200000, dtype=np.float64)) is None
        view = p.recv(5)
        assert h.send({"a": {"b": view}, "c": big_ints()}) is None
        got = p.recv(5)
        assert _pymizu._view_check(got["a"]["b"])
        assert np.array_equal(np.asarray(got["a"]["b"]), np.asarray(view))
    finally:
        p.destroy()
        h.destroy()
    # two leaves referencing one region: one counted add each
    h, p = foreign_pair()
    try:
        assert h.send(np.arange(200000, dtype=np.float64)) is None
        view = p.recv(5)
        assert h.send([view, view, 1] + big_ints()) is None
        rc = view.base.refcount
        got = p.recv(5)
        assert _pymizu._view_check(got[0]) and _pymizu._view_check(got[1])
        assert view.base.refcount == rc + 2
        assert np.array_equal(np.asarray(got[1]), np.asarray(view))
    finally:
        p.destroy()
        h.destroy()


def test_mizl_tree_remote_leaf_caps_decline():
    # a peer short of MIZU_CAP_MIZL_REF gets the 'I' by-value copy
    h, p = foreign_pair(caps=CAPS_R_LAYOUT & ~_pymizu.MIZU_CAP_MIZL_REF)
    try:
        assert h.send(np.arange(200000, dtype=np.float64)) is None
        view = p.recv(5)
        assert _pymizu._view_check(view)
        assert h.send([view, 1] + big_ints()) is None
        got = p.recv(5)
        assert not _pymizu._view_check(got[0])
        assert np.array_equal(np.asarray(got[0]), np.asarray(view))
    finally:
        p.destroy()
        h.destroy()


def test_mizl_tree_caps_decline():
    # a peer short of MIZL takes the 'I' copy (a short-cap strlist too)
    h, p = foreign_pair(caps=_pymizu.MIZU_CAP_MIZS | _pymizu.MIZU_CAP_ATTRS)
    try:
        assert h.send(big_ints()) is None
        got = p.recv(5)
        assert type(got) is list and got[:3] == [0, 1, 2]
    finally:
        p.destroy()
        h.destroy()
    h, p = foreign_pair(caps=_pymizu.MIZU_CAP_ATTRS | _pymizu.MIZU_CAP_MIZL)
    try:
        assert h.send(["x"] * 20000) is None
        assert p.recv(5) == ["x"] * 20000
    finally:
        p.destroy()
        h.destroy()


def test_mizl_tree_below_floor_copies():
    h, p = foreign_pair()
    try:
        assert h.send({"k": [1, 2, 3]}) is None
        got = p.recv(5)
        assert got == {"k": [1, 2, 3]}
        assert not _pymizu._view_check(got["k"][0])
    finally:
        p.destroy()
        h.destroy()


def test_mizl_tree_depth_cap():
    deep = []
    for _ in range(_pymizu.MIZU_IX_DEPTH_MAX + 1):
        deep = [deep]
    h, p = foreign_pair()
    try:
        import pytest

        with pytest.raises(pymizu.DeclinedError, match="depth"):
            h.send(deep)
    finally:
        p.destroy()
        h.destroy()


def test_np_type_probe_reprobes_after_numpy_import(tmp_path):
    # a stage that ran the buffer-type probes before numpy was importable
    # (an early scalar send) must not cache "no numpy" forever — the
    # reader's first vector imports numpy, and a datetime64 array must
    # still find its temporal home
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import sys

                from pymizu import _pymizu

                assert "numpy" not in sys.modules
                h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
                p, _ = _pymizu._channel_attach(
                    h.token, _ident=(_pymizu.MIZU_LANG_R, 0)
                )
                p.ready_set()
                assert h.ready_wait(10)
                assert h.send(True) is None   # the probes run pre-numpy
                assert p.recv(5) is True
                import numpy as np

                d = np.array(["2022-03-21"], dtype="datetime64[D]")
                assert h.send(d) is None
                got = p.recv(5)
                assert np.asarray(got) == d
                p.destroy()
                h.destroy()
                """
            ),
        ],
        cwd=pathlib.Path(__file__).parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.skipif(os.name == "nt", reason="RLIMIT_NOFILE is Unix-only")
def test_layout_roots_decline_to_copy_under_fd_starvation():
    # a failed spill checkout declines each layout root to the 'I' copy:
    # the values cross intact through the arena
    resource = pytest.importorskip("resource")
    import fcntl

    def open_fds():
        n = 0
        for fd in range(256):
            try:
                fcntl.fcntl(fd, fcntl.F_GETFD)
                n += 1
            except OSError:
                pass
        return n

    h = _pymizu._channel_new(64, 1024, 1 << 20, False, b"")
    p, _ = _pymizu._channel_attach(
        h.token, _ident=(_pymizu.MIZU_LANG_R, CAPS_R_LAYOUT)
    )
    p.ready_set()
    assert h.ready_wait(10)
    strs = [f"value-{k}-{'x' * 40}" for k in range(3000)]
    arr = np.arange(16000, dtype=np.float64).reshape(80, 200)
    tree = {f"k{k}": k for k in range(4000)}
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    armed = False
    for _ in range(8):
        resource.setrlimit(resource.RLIMIT_NOFILE, (open_fds(), hard))
        try:
            fd = os.open("/dev/null", os.O_RDONLY)
        except OSError:
            armed = True
            break
        os.close(fd)
    try:
        if not armed:
            pytest.skip("fd starvation not effective on this platform")
        for v in (strs, arr, tree):
            h.send(v)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert p.recv(10) == strs
    got = p.recv(10)
    assert isinstance(got, np.ndarray) and np.array_equal(got, arr)
    assert p.recv(10) == tree
    p.destroy()
    h.destroy()
