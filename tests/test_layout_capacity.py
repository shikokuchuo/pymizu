"""Release-capacity pins for the layout writers and their test leaf hook."""

import numpy as np
import pytest
from tests.helpers import BufferFailAfterFirst
from tests.ix_notation import IX_ATTR_TAG, IX_HDR, IX_VEC_HDR

import pymizu
from pymizu import _pymizu

CAPS_R = (
    _pymizu.MIZU_CAP_MIZS
    | _pymizu.MIZU_CAP_ATTRS
    | _pymizu.MIZU_CAP_MIZL
    | _pymizu.MIZU_CAP_TASKREF
    | _pymizu.MIZU_CAP_MIZL_REF
    | _pymizu.MIZU_CAP_LABELED_STR
)


def foreign_pair(caps=CAPS_R):
    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(h.token, _ident=(_pymizu.MIZU_LANG_R, caps))
    p.ready_set()
    assert h.ready_wait(10)
    return h, p


def stream_body_blob(stream, body_bytes):
    body_off = IX_HDR + IX_ATTR_TAG + IX_VEC_HDR
    body_end = body_off + body_bytes
    return stream[body_off:body_end], stream[:IX_HDR] + stream[body_end:]


def align64(n):
    return (n + 63) & ~63


@pytest.mark.parametrize(
    "value",
    [
        ["a", "bc"],
        [None, "x"],
        ["", "z", None, "last"],
    ],
)
def test_mizs_exact_probe_extent_and_short_canaries(value):
    body, blob = _pymizu._layout_leaf(value)
    assert blob == b""

    n = len(value)
    offsets = align64((n + 7) // 8)
    encoding = offsets + align64(8 * (n + 1))
    data = encoding + align64(n)
    encoded = [s.encode() if s is not None else None for s in value]
    assert len(body) == data + sum(len(s or b"") for s in encoded)

    expected_offsets = [0]
    for s in encoded:
        expected_offsets.append(expected_offsets[-1] + len(s or b""))
    assert body[offsets : offsets + 8 * (n + 1)] == b"".join(
        off.to_bytes(8, "little", signed=True) for off in expected_offsets
    )
    validity = int.from_bytes(body[: (n + 7) // 8], "little")
    for i, s in enumerate(encoded):
        assert bool(validity & (1 << i)) is (s is not None)
        assert body[encoding + i] == (0 if s is None else 1)
    assert body[data:] == b"".join(s or b"" for s in encoded)


def test_mizs_probe_sized_root_publishes_exact_value():
    value = [f"item-{i}-{'x' * 20}" for i in range(3000)]
    h, p = foreign_pair()
    try:
        assert h.send(value) is None
        assert p.recv(10).to_list() == value
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.parametrize(
    "value",
    [
        np.arange(6, dtype=np.int32).reshape(2, 3),
        np.arange(12, dtype=np.float64).reshape(3, 4)[:, ::-1],
        np.array(["2022-03-21", "NaT"], dtype="datetime64[D]"),
        np.array([90, 135], dtype="timedelta64[s]"),
    ],
)
def test_mizh_body_and_attrs_exact_fit_and_short_canaries(value):
    body, blob = _pymizu._layout_leaf(value)
    want_body, want_blob = stream_body_blob(
        _pymizu._write_stream(value), len(body)
    )
    assert body == want_body
    assert blob == want_blob


def test_mizh_labeled_attr_callbacks_use_capacity():
    value = np.arange(6, dtype=np.int32).reshape(2, 3).view(pymizu.DimArray)
    value.dimnames = (("r1", "r2"), ("c1", "c2", "c3"))
    body, blob = _pymizu._layout_leaf(value)
    want_body, want_blob = stream_body_blob(
        _pymizu._write_stream(value), len(body)
    )
    assert body == want_body
    assert blob == want_blob

    named = np.arange(3, dtype=np.float64).view(pymizu.DimArray)
    named.names = ("a", None, "c")
    body, blob = _pymizu._layout_leaf(named)
    want_body, want_blob = stream_body_blob(
        _pymizu._write_stream(named), len(body)
    )
    assert body == want_body
    assert blob == want_blob


def test_mizs_labeled_attr_callbacks_use_capacity():
    named = pymizu.StringVector(["a", None, "c"])
    named.names = ("first", None, "third")
    body, blob = _pymizu._layout_leaf(named)
    stream = _pymizu._write_stream(named)
    assert body.endswith(b"ac")
    assert blob[IX_HDR:] == stream[-(len(blob) - IX_HDR) :]

    value = pymizu.StringVector(list("abcdef"))
    value.dim = (2, 3)
    value.dimnames = (("r1", None), ("c1", "c2", "c3"))
    value.axis_names = ("row", "column")
    body, blob = _pymizu._layout_leaf(value)
    stream = _pymizu._write_stream(value)
    assert body.endswith(b"abcdef")
    assert blob[IX_HDR:] == stream[-(len(blob) - IX_HDR) :]


def test_mizl_recursive_exact_extent_and_failure_rollback():
    h, p = foreign_pair()
    try:
        value = {
            "outer": {
                "strings": ["x", "y", None],
                "matrix": np.arange(40000, dtype=np.float64).reshape(200, 200),
            },
            "tail": list(range(1000)),
        }
        assert h.send(value) is None
        got = p.recv(10)
        assert got["outer"]["strings"].to_list() == ["x", "y", None]
        assert np.array_equal(
            np.asarray(got["outer"]["matrix"]), value["outer"]["matrix"]
        )
        assert [x.item() for x in got["tail"][:3]] == [0, 1, 2]

        refusing = BufferFailAfterFirst(
            np.arange(3, dtype=np.float64), fail_after=3
        )
        with pytest.raises(pymizu.MizuError, match="no longer eligible"):
            h.send([np.arange(40000, dtype=np.float64), refusing])
        assert h.send({"after": [1, 2, 3]}) is None
        assert p.recv(10) == {"after": [1, 2, 3]}
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.skipif(
    not hasattr(_pymizu, "_test_fail"), reason="requires MIZU_TEST_HOOKS"
)
@pytest.mark.parametrize(
    "value",
    [
        [f"item-{i}-{'x' * 20}" for i in range(3000)],
        np.arange(40000, dtype=np.float64).reshape(200, 200),
        {"tail": list(range(40000))},
        pymizu.StringVector(f"item-{i}-{'x' * 20}" for i in range(3000)),
    ],
    ids=["mizs", "mizh", "mizl", "mizs-labeled"],
)
def test_layout_underwrite_is_unpublished_and_next_send_succeeds(value):
    if type(value) is pymizu.StringVector:
        value.names = tuple(f"n{i}" for i in range(len(value)))
    h, p = foreign_pair()
    try:
        before = _pymizu._test_fail_hits("short-rewrite")
        _pymizu._test_fail("short-rewrite")
        with pytest.raises(
            pymizu.MizuError, match="layout writer size/capacity"
        ):
            h.send(value)
        assert _pymizu._test_fail_hits("short-rewrite") == before + 1
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        assert h.send({"after": 1}) is None
        assert p.recv(timeout=5) == {"after": 1}
    finally:
        p.destroy()
        h.destroy()


class ChangingLabels(list):
    def __init__(self, n):
        super().__init__(["long-label"] * n)
        self.calls = 0

    def __getitem__(self, index):
        self.calls += 1
        if self.calls > 2 * len(self):
            return f"x{index}"
        return super().__getitem__(index)


def test_layout_label_change_between_size_and_write_rolls_back():
    h, p = foreign_pair(CAPS_R | _pymizu.MIZU_CAP_LABELED)
    value = np.arange(40_000, dtype=np.float64).view(pymizu.DimArray)
    value.names = ChangingLabels(len(value))
    try:
        with pytest.raises(
            pymizu.MizuError, match="layout writer size/capacity mismatch"
        ):
            h.send(value)
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        assert h.send({"after": 1}) is None
        assert p.recv(timeout=5) == {"after": 1}
    finally:
        p.destroy()
        h.destroy()


def test_layout_string_label_change_between_size_and_write_rolls_back():
    h, p = foreign_pair()
    value = pymizu.StringVector(f"s{i}" for i in range(40000))
    value.names = ChangingLabels(len(value))
    try:
        with pytest.raises(
            pymizu.MizuError, match="layout writer size/capacity mismatch"
        ):
            h.send(value)
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        assert h.send({"after": 1}) is None
        assert p.recv(timeout=5) == {"after": 1}
    finally:
        p.destroy()
        h.destroy()


class OwnerClearingLabels(list):
    def __init__(self, owner, clear_at=None):
        super().__init__(f"n{i}" for i in range(len(owner)))
        self.owner = owner
        self.clear_at = clear_at
        self.calls = 0

    def __getitem__(self, index):
        self.calls += 1
        if self.calls == self.clear_at:
            self.owner.clear()
        return super().__getitem__(index)


def test_layout_nested_string_owner_change_during_labels_stays_consistent():
    h, p = foreign_pair()
    value = pymizu.StringVector(f"s{i}" for i in range(40000))
    labels = OwnerClearingLabels(value)
    value.names = labels
    try:
        assert (
            h.send({"payload": [1, value], "pad": list(range(20000))}) is None
        )
        assert p.recv(10)["payload"][1].to_list() == value

        value = pymizu.StringVector(f"s{i}" for i in range(40000))
        expected = list(value)
        labels = OwnerClearingLabels(value, labels.calls - len(value) + 1)
        value.names = labels
        expected_names = tuple(labels)
        assert (
            h.send({"payload": [1, value], "pad": list(range(20000))}) is None
        )
        assert len(value) == 0
        got = p.recv(10)["payload"][1]
        assert got.to_list() == expected
        assert got.names == expected_names
        assert h.send({"after": 1}) is None
        assert p.recv(timeout=5) == {"after": 1}
    finally:
        p.destroy()
        h.destroy()


class FailOnceAfterValidation(list):
    def __init__(self, values, validation_calls):
        super().__init__(values)
        self.validation_calls = validation_calls
        self.calls = 0
        self.failed = False

    def __getitem__(self, index):
        self.calls += 1
        if self.calls == self.validation_calls + 1:
            self.failed = True
            raise IndexError("labels changed")
        return super().__getitem__(index)


def test_layout_names_failure_during_size_falls_back():
    h, p = foreign_pair(CAPS_R | _pymizu.MIZU_CAP_LABELED)
    value = np.arange(40_000, dtype=np.float64).view(pymizu.DimArray)
    expected = tuple(f"n{i}" for i in range(len(value)))
    labels = FailOnceAfterValidation(expected, len(value))
    value.names = labels
    try:
        assert h.send(value) is None
        got = p.recv(10)
        assert labels.failed
        assert got.names == expected
        assert np.array_equal(np.asarray(got), np.asarray(value))
        assert h.send({"after": 1}) is None
        assert p.recv(timeout=5) == {"after": 1}
    finally:
        p.destroy()
        h.destroy()


def test_layout_dimnames_failure_during_size_falls_back():
    h, p = foreign_pair(CAPS_R | _pymizu.MIZU_CAP_LABELED)
    value = np.arange(40_000, dtype=np.float64).reshape(200, 200)
    value = value.view(pymizu.DimArray)
    expected = (
        tuple(f"r{i}" for i in range(200)),
        tuple(f"c{i}" for i in range(200)),
    )
    dimnames = FailOnceAfterValidation(expected, 2)
    value.dimnames = dimnames
    try:
        assert h.send(value) is None
        got = p.recv(10)
        assert dimnames.failed
        assert got.dimnames == expected
        assert np.array_equal(np.asarray(got), np.asarray(value))
        assert h.send({"after": 1}) is None
        assert p.recv(timeout=5) == {"after": 1}
    finally:
        p.destroy()
        h.destroy()


def test_mizl_remote_validity_tail_has_exact_final_extent():
    h, p = foreign_pair()
    try:
        value = np.arange(200000, dtype=np.float64)
        assert h.send(value) is None
        view = p.recv(10)
        assert _pymizu._view_check(view)
        assert (
            h.send({"outer": {"remote": view}, "pad": list(range(20000))})
            is None
        )
        got = p.recv(10)
        remote = got["outer"]["remote"]
        assert _pymizu._view_check(remote)
        assert remote.base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD
        assert np.array_equal(np.asarray(remote), value)
    finally:
        p.destroy()
        h.destroy()
