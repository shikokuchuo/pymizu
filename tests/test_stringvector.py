import copy
import ctypes
import pickle
from contextlib import contextmanager

import pytest
from tests.helpers import foreign_pair

import pymizu
from pymizu import _pymizu

LABELED_CAPS = (
    _pymizu.MIZU_CAP_MIZS
    | _pymizu.MIZU_CAP_ATTRS
    | _pymizu.MIZU_CAP_MIZL
    | _pymizu.MIZU_CAP_MIZL_REF
    | _pymizu.MIZU_CAP_LABELED_STR
)


def assert_same(got, want):
    assert type(got) is pymizu.StringVector
    assert got == list(want)
    assert got.names == want.names
    assert got.dim == want.dim
    assert got.dimnames == want.dimnames
    assert got.axis_names == want.axis_names


def named(values=("a", None, "c")):
    out = pymizu.StringVector(values)
    out.names = tuple(None if x is None else f"name-{x}" for x in values)
    return out


def matrix(n=6):
    out = pymizu.StringVector(f"s{i}" for i in range(n))
    out.dim = (2, n // 2)
    out.dimnames = (("r1", None), tuple(f"c{i}" for i in range(n // 2)))
    out.axis_names = ("row", "column")
    return out


class StringViewPrefix(ctypes.Structure):
    _fields_ = [
        ("refcnt", ctypes.c_ssize_t),
        ("type", ctypes.c_void_p),
        ("owner", ctypes.c_void_p),
        ("validity", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("encoding", ctypes.c_void_p),
        ("data", ctypes.c_void_p),
        ("n", ctypes.c_int64),
        ("str_bytes", ctypes.c_int64),
        ("attrs", ctypes.c_void_p),
        ("attrs_size", ctypes.c_size_t),
    ]


@contextmanager
def string_label_blob(view, blob):
    assert type(view).__name__ == "_ShmStrView"
    storage = ctypes.create_string_buffer(blob)
    raw = StringViewPrefix.from_address(id(view))
    saved = raw.attrs, raw.attrs_size
    raw.attrs = ctypes.addressof(storage)
    raw.attrs_size = len(blob)
    try:
        yield
    finally:
        raw.attrs, raw.attrs_size = saved


def test_stringvector_rebuilds_drop_labels():
    value = matrix()
    for got, expected in (
        (value[:], list(value)),
        (value[1:], list(value)[1:]),
        (value.copy(), list(value)),
        (copy.copy(value), list(value)),
        (copy.deepcopy(value), list(value)),
        (pickle.loads(pickle.dumps(value)), list(value)),
    ):
        assert type(got) is pymizu.StringVector
        assert got == expected
        assert got.names is None
        assert got.dim is None
        assert got.dimnames is None
        assert got.axis_names is None
    assert type(value + value) is list
    assert type(value * 2) is list


def test_stringvector_inline_forms_roundtrip_byte_exactly():
    empty = pymizu.StringVector()
    empty.dim = (0, 2)
    empty_later = pymizu.StringVector()
    empty_later.dim = (2, 0)
    empty_later.dimnames = (("r1", "r2"), ())
    empty_overflow = pymizu.StringVector()
    empty_overflow.dim = (2**31 - 1, 2**31 - 1, 2**31 - 1, 0)
    empty_overflow.dimnames = (None, None, None, ())
    missing = pymizu.StringVector([None])
    missing.names = (None,)
    for value in (
        named(),
        matrix(),
        empty,
        empty_later,
        empty_overflow,
        missing,
    ):
        stream = _pymizu._write_stream(value)
        got = _pymizu._read_stream(stream)
        assert_same(got, value)
        assert _pymizu._write_stream(got) == stream


@pytest.mark.parametrize(
    "assign",
    [
        lambda x: setattr(x, "names", ("too", "short")),
        lambda x: setattr(x, "names", (1, 2, 3)),
        lambda x: setattr(x, "dim", (3,)),
        lambda x: setattr(x, "dim", (4,)),
        lambda x: setattr(x, "dim", (-3,)),
        lambda x: setattr(x, "dim", (True,)),
        lambda x: setattr(x, "dimnames", (("a", "b", "c"),)),
        lambda x: setattr(x, "axis_names", ("axis",)),
    ],
    ids=(
        "names-length",
        "names-type",
        "names-and-dim",
        "dim-product",
        "dim-negative",
        "dim-type",
        "dimnames-without-dim",
        "axis-without-dimnames",
    ),
)
def test_stringvector_labels_validate_at_send(assign):
    value = named()
    assign(value)
    with pytest.raises(pymizu.DeclinedError):
        _pymizu._write_stream(value)


def test_stringvector_dimnames_validate_at_send():
    value = matrix()
    value.dimnames = (("only-one-axis"),)
    with pytest.raises(pymizu.DeclinedError, match="one entry per dim axis"):
        _pymizu._write_stream(value)
    value = matrix()
    value.dimnames = (("short",), ("c0", "c1", "c2"))
    with pytest.raises(pymizu.DeclinedError, match="2 entries"):
        _pymizu._write_stream(value)
    value = matrix()
    value.axis_names = ("row",)
    with pytest.raises(pymizu.DeclinedError, match="2 entries"):
        _pymizu._write_stream(value)


@pytest.mark.parametrize(
    ("dim", "match"),
    [
        (6, "sequence of non-negative ints"),
        ((), "entries"),
        ((1,) * 33, "entries"),
        ((2, "3"), "only non-negative ints"),
        ((-2, -3), "non-negative int32"),
        ((2**31, 1), "non-negative int32"),
        ((2**70, 1), "non-negative int32"),
        ((2**31 - 1,) * 3, "overflows"),
        ((2, 4), "equal the string count"),
    ],
)
def test_stringvector_dim_validates_at_send(dim, match):
    value = pymizu.StringVector(f"s{i}" for i in range(6))
    value.dim = dim
    with pytest.raises(pymizu.DeclinedError, match=match):
        _pymizu._write_stream(value)


def test_string_view_declines_what_has_no_str_form():
    pa = pytest.importorskip("pyarrow")
    n = 12000
    values = [f"s{i}" for i in range(n)]
    native, latin1 = b"\0", b"\2"
    h, p = foreign_pair(LABELED_CAPS)
    try:
        assert h.send(values) is None
        view = p.recv(10)
        raw = StringViewPrefix.from_address(id(view))
        data = ctypes.string_at(raw.data, raw.str_bytes)
        offsets = ctypes.string_at(raw.offsets, 8 * (n + 1))
        backwards = offsets[:56] + b"\xff" * 8 + offsets[64:]
        # the mapping is read-only, so the view is pointed at altered copies
        for altered, match in (
            ({"encoding": latin1 * n}, "string 0 has an encoding"),
            ({"offsets": backwards}, "invalid string data"),
            (
                {"encoding": native * n, "data": b"\xff" + data[1:]},
                "(?i)utf-8",
            ),
        ):
            saved = {field: getattr(raw, field) for field in altered}
            copies = {
                field: ctypes.create_string_buffer(b, len(b))
                for field, b in altered.items()
            }
            for field, copied in copies.items():
                setattr(raw, field, ctypes.addressof(copied))
            try:
                with pytest.raises(
                    (pymizu.MizuError, UnicodeDecodeError), match=match
                ):
                    view.to_list()
                with pytest.raises(pymizu.MizuError, match=match):
                    pa.array(view)
            finally:
                for field, address in saved.items():
                    setattr(raw, field, address)
        assert view.to_list() == values
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.parametrize("values", [[1], [None, "x", 2]])
def test_unlabeled_stringvector_validates_values(values):
    with pytest.raises(pymizu.DeclinedError, match="str or None"):
        _pymizu._write_stream(pymizu.StringVector(values))


def test_ordinary_list_subclasses_keep_their_behavior():
    class OtherList(list):
        pass

    value = OtherList(["a", "b"])
    value.names = ("a", "b")
    with pytest.raises(pymizu.DeclinedError, match="OtherList"):
        _pymizu._write_stream(value)
    assert _pymizu._read_stream(_pymizu._write_stream(["a", "b"])) == [
        "a",
        "b",
    ]


def test_labeled_string_capability_is_never_stripped():
    h, p = foreign_pair(LABELED_CAPS & ~_pymizu.MIZU_CAP_LABELED_STR)
    try:
        for value in (named(), matrix(12000)):
            with pytest.raises(pymizu.DeclinedError, match="labeled string"):
                h.send(value)
        assert h.send("after") is None
        assert p.recv(5) == "after"
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.parametrize(
    "remove", [_pymizu.MIZU_CAP_MIZS, _pymizu.MIZU_CAP_ATTRS]
)
def test_labeled_string_large_inline_fallback(remove):
    h, p = foreign_pair(LABELED_CAPS & ~remove)
    try:
        value = matrix(12000)
        assert h.send(value) is None
        got = p.recv(10)
        assert_same(got, value)
    finally:
        p.destroy()
        h.destroy()


def test_labeled_mizs_lazy_labels_materialize_and_ref():
    value = named(tuple(f"s{i}" for i in range(12000)))
    h, p = foreign_pair(LABELED_CAPS)
    try:
        assert h.send(value) is None
        got = p.recv(10)
        assert type(got).__name__ == "_ShmStrView"
        assert _pymizu._view_check(got)
        assert p.send(got) is None
        back = h.recv(10)
        assert type(back).__name__ == "_ShmStrView"
        assert got.names is got.names
        assert got.names == value.names
        assert got.dim is None
        assert got.dimnames is None
        assert got.axis_names is None
        materialized = got.to_list()
        assert_same(materialized, value)
        assert back.names == value.names
        assert back.to_list() == materialized
    finally:
        p.destroy()
        h.destroy()


@pytest.mark.parametrize(
    ("blob", "match"),
    [
        (_pymizu._write_stream({"names": ["short"]}), "names length"),
        (_pymizu._write_stream({"dim": True}), "dim must be int or intv"),
        (
            _pymizu._write_stream({"dim": 12000, "dimnames": [["short"]]}),
            "dimnames or axis-names length",
        ),
    ],
    ids=("names-length", "dim-logical", "dimnames-length"),
)
def test_malformed_label_blob_direct_and_nested_ref_decline(blob, match):
    value = named(tuple(f"s{i}" for i in range(12000)))
    h, p = foreign_pair(LABELED_CAPS)
    try:
        assert h.send(value) is None
        view = p.recv(10)
        with string_label_blob(view, blob):
            assert not _pymizu._view_check(view)
            with pytest.raises(pymizu.MizuError, match=match):
                p.send(view)
        with string_label_blob(view, blob):
            with pytest.raises(pymizu.DeclinedError, match=match):
                h.send({"nested": view})
    finally:
        p.destroy()
        h.destroy()


def test_string_label_ref_accepts_scalar_string_forms():
    value = pymizu.StringVector(["x" * 120000])
    value.names = ("label",)
    h, p = foreign_pair(LABELED_CAPS)
    try:
        assert h.send(value) is None
        view = p.recv(10)
        with string_label_blob(
            view, _pymizu._write_stream({"names": "label"})
        ):
            assert _pymizu._view_check(view)
            assert p.send(view) is None
        back = h.recv(10)
        assert back.names == value.names
        assert back.to_list() == value
    finally:
        p.destroy()
        h.destroy()

    value = pymizu.StringVector(["x" * 120000])
    value.dim = (1,)
    value.dimnames = (("axis",),)
    h, p = foreign_pair(LABELED_CAPS)
    try:
        assert h.send(value) is None
        view = p.recv(10)
        blob = _pymizu._write_stream({"dim": 1, "dimnames": [["axis"]]})
        with string_label_blob(view, blob):
            assert _pymizu._view_check(view)
    finally:
        p.destroy()
        h.destroy()


def test_labeled_mizs_matrix_and_nested_mizl_leaf():
    value = matrix(12000)
    h, p = foreign_pair(LABELED_CAPS)
    try:
        assert h.send(value) is None
        got = p.recv(10)
        assert type(got).__name__ == "_ShmStrView"
        assert _pymizu._view_check(got)
        assert got.dim == value.dim
        assert got.dimnames == value.dimnames
        assert got.axis_names == value.axis_names
        assert_same(got.to_list(), value)

        nested = {"payload": [1, value], "pad": list(range(20000))}
        assert h.send(nested) is None
        got = p.recv(10)
        leaf = got["payload"][1]
        assert type(leaf).__name__ == "_ShmStrView"
        assert leaf.dim == value.dim
        assert leaf.dimnames == value.dimnames
        assert leaf.axis_names == value.axis_names
        assert_same(leaf.to_list(), value)
    finally:
        p.destroy()
        h.destroy()


def test_nested_view_without_mizs_uses_labeled_inline_form():
    value = named(tuple(f"s{i}" for i in range(12000)))
    h0, p0 = foreign_pair(LABELED_CAPS)
    h, p = foreign_pair(LABELED_CAPS & ~_pymizu.MIZU_CAP_MIZS)
    try:
        assert h0.send(value) is None
        view = p0.recv(10)
        assert h.send({"nested": view}) is None
        got = p.recv(10)["nested"]
        assert_same(got, value)
    finally:
        p.destroy()
        h.destroy()
        p0.destroy()
        h0.destroy()


@pytest.mark.parametrize("shape", ["names", "dim", "dimnames", "axis-names"])
def test_labeled_string_uses_its_actual_depth(shape):
    value = named()
    extra = 2
    if shape != "names":
        value = matrix()
        value.axis_names = None
        extra = 3
    if shape == "dim":
        value.dimnames = None
        extra = 2
    elif shape == "axis-names":
        value.axis_names = ("row", "column")
        extra = 5
    depth = _pymizu.MIZU_IX_DEPTH_MAX - extra
    nested = value
    for _ in range(depth):
        nested = [nested]
    got = _pymizu._read_stream(_pymizu._write_stream(nested))
    for _ in range(depth):
        got = got[0]
    assert_same(got, value)
    for _ in range(depth + 1):
        value = [value]
    with pytest.raises(pymizu.DeclinedError, match="depth cap"):
        _pymizu._write_stream(value)


def test_labeled_string_remote_leaf_keeps_cap_conjunction():
    value = named(tuple(f"s{i}" for i in range(12000)))
    h, p = foreign_pair(LABELED_CAPS)
    try:
        assert h.send(value) is None
        view = p.recv(10)
        assert h.send({"remote": view, "pad": list(range(20000))}) is None
        got = p.recv(10)["remote"]
        assert type(got).__name__ == "_ShmStrView"
        assert _pymizu._view_check(got)
        assert got.names == value.names
    finally:
        p.destroy()
        h.destroy()
