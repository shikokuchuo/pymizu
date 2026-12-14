"""Conversion staging and Arrow PyCapsule interop: every fixed-width
numeric dtype crosses to R with correct NA handling — numpy via the
buffer protocol, Arrow producers (pyarrow, polars) via
``__arrow_c_array__`` — and a received view exports to any Arrow consumer
zero-copy. R-side type and NA assertions use a real R peer (the
skip_if_no_child_mizu() mirror); the rest use a Python echo peer."""

import ctypes
import gc
import os
import warnings

import pytest
from tests.helpers import (
    RawArrowStream,
    _exporter,
    foreign_pair,
    identity,
    kill_and_reap,
    na_int,
    na_int64,
    na_real,
    pair_up,
    past_floor,
    r_view_peer,
    ret_arrow_nulls,
    ret_int64_array,
    scalar_cplx,
    scalar_double,
    square,
)

import pymizu

np = pytest.importorskip("numpy", reason="numpy not installed")
pa = pytest.importorskip("pyarrow", reason="pyarrow not installed")

CAPS_U64_LESS = pymizu._pymizu.MIZU_PY_CAPS & ~(
    pymizu._pymizu.MIZU_CAP_MIZL_U64V
    | pymizu._pymizu.MIZU_CAP_LABELED
    | pymizu._pymizu.MIZU_CAP_ORDERED
)

ECHO_PEER = """
import pymizu
while True:
    x = ch.recv()
    if x is pymizu.CLOSED or x is pymizu.PEER_GONE:
        break
    ch.send(x)
"""

# The R checker peer: read a spec string, read a vector, assert its type
# and values (NA positions included), echo it back — or send the error
# message instead of the echo. The int64 specs assert the bit patterns
# (little-endian int64 encodings riding REALSXP storage), so the checker
# needs no bit64 install.
R_CHECK = r"""
i64le <- function(v) writeBin(unclass(v), raw(), size = 8L, endian = "little")
repeat {
  spec <- mizu::mizu_recv(ch, timeout = 30)
  if (inherits(spec, "mizu_sentinel")) break
  x <- mizu::mizu_recv(ch, timeout = 30)
  ok <- tryCatch({
    switch(spec,
      raw = stopifnot(is.raw(x), identical(x, as.raw(c(0, 127, 255)))),
      int = stopifnot(is.integer(x), identical(x, c(-1L, 2L, 3L))),
      intpos = stopifnot(is.integer(x), identical(x, c(1L, 2L, 3L))),
      dbl = stopifnot(is.double(x), identical(x, c(-1, 2, 3))),
      u32max = stopifnot(is.double(x), identical(x, c(0, 1, 4294967295))),
      i64 = stopifnot(
        inherits(x, "integer64"),
        identical(i64le(x), as.raw(c(0xff, 0xff, 0xff, 0xff,
                                    0xff, 0xff, 0xff, 0xff,
                                    2, 0, 0, 0, 0, 0, 0, 0,
                                    3, 0, 0, 0, 0, 0, 0, 0)))),
      i64pos = stopifnot(
        inherits(x, "integer64"),
        identical(i64le(x), as.raw(c(1, 0, 0, 0, 0, 0, 0, 0,
                                    2, 0, 0, 0, 0, 0, 0, 0,
                                    3, 0, 0, 0, 0, 0, 0, 0)))),
      i64max = stopifnot(
        inherits(x, "integer64"),
        identical(i64le(x), as.raw(c(0, 0, 0, 0, 0, 0, 0x20, 0,
                                    0xff, 0xff, 0xff, 0xff,
                                    0xff, 0xff, 0xff, 0x7f)))),
      i64na1 = stopifnot(
        inherits(x, "integer64"),
        identical(i64le(x), as.raw(c(0, 0, 0, 0, 0, 0, 0, 0x80)))),
      i64edge = stopifnot(
        inherits(x, "integer64"),
        identical(i64le(x), as.raw(c(0, 0, 0, 0, 0, 0, 0x20, 0,
                                    0, 0, 0, 0, 0, 0, 0xe0, 0xff)))),
      i64big = stopifnot(
        inherits(x, "integer64"),
        identical(i64le(x), as.raw(c(1, 0, 0, 0, 0, 0, 0x20, 0,
                                    0xff, 0xff, 0xff, 0xff,
                                    0xff, 0xff, 0xdf, 0xff)))),
      i64na24 = stopifnot(
        inherits(x, "integer64"),
        identical(i64le(x), as.raw(c(2, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0x80,
                                    4, 0, 0, 0, 0, 0, 0, 0)))),
      i64na2 = stopifnot(
        inherits(x, "integer64"),
        identical(i64le(x), as.raw(c(1, 0, 0, 0, 0, 0, 0x20, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0x80)))),
      lgl = stopifnot(is.logical(x), identical(x, c(TRUE, FALSE, TRUE))),
      cplx = stopifnot(is.complex(x), identical(x, c(1+2i, -3+0.5i))),
      intna = stopifnot(is.integer(x), identical(x, c(1L, NA_integer_, 3L))),
      lglena = stopifnot(is.logical(x), identical(x, c(TRUE, NA, FALSE))),
      dblna = stopifnot(is.double(x), identical(x, c(1.5, NA_real_, 3.5))),
      intmin = stopifnot(is.integer(x), length(x) == 3L,
                         is.na(x[1]), identical(x[2:3], c(1L, NA_integer_))),
      int5 = stopifnot(is.integer(x),
                       identical(x, c(10L, 20L, 30L, 40L, 50L))),
      empty_int = stopifnot(is.integer(x), length(x) == 0L),
      empty_dbl = stopifnot(is.double(x), length(x) == 0L),
      stop("unknown spec")
    )
    TRUE
  }, error = function(e) conditionMessage(e))
  mizu::mizu_send(ch, if (isTRUE(ok)) x else ok)
}
"""


@pytest.fixture
def echo():
    ch = pymizu.Channel.create(ECHO_PEER)
    yield ch
    ch.close()


@pytest.fixture
def pool():
    p = pymizu.Pool.create(2)
    yield p
    p.stop()


@pytest.fixture(scope="module")
def r_mizu():
    """The shipped R-peer launcher; its probe is the
    skip_if_no_child_mizu() mirror."""
    try:
        return pymizu.r_launcher()
    except pymizu.MizuError:
        pytest.skip(
            "Rscript with the mizu package (source-drop support) not available"
        )


@pytest.fixture
def rcheck(r_mizu):
    ch = pymizu.Channel.create(R_CHECK, launcher=r_mizu)
    yield ch
    ch.close()


def r_case(ch, spec, payload):
    assert ch.send(spec) is None
    assert ch.send(payload) is None
    got = ch.recv(timeout=30)
    if isinstance(got, str):
        raise AssertionError(f"R check failed for {spec!r}: {got}")
    return got


def _mapview(arr):
    # the _MapOutView at the end of the .base chain: arr.base for m == 1,
    # one link deeper past the reshape for m > 1 — it has no .refcount,
    # so the walk keys on the dunder
    base = getattr(arr, "base", None)
    while base is not None and not hasattr(base, "__arrow_c_array__"):
        base = getattr(base, "base", None)
    return base


def _settle_producer(ch):
    # the producer's loan on the view's region releases at the peer's
    # first reap after consumer-done — one echo round-trip forces it, so
    # the refcount baseline in the export tests is the view's loan alone
    assert ch.send(0) is None
    assert ch.recv(timeout=5) == 0


# A minimal __arrow_c_array__ producer over (patched) pyarrow capsules, for
# the shapes pyarrow itself will not export (null_count == -1, an
# already-consumed struct, ...).
_lib = ctypes.pythonapi
_lib.PyCapsule_GetPointer.restype = ctypes.c_void_p
_lib.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]


class _ArrowArray(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("buffers", ctypes.c_void_p),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


class _PatchedArray:
    def __init__(self, arr, null_count=None):
        self._caps = arr.__arrow_c_array__()
        if null_count is not None:
            ap = _lib.PyCapsule_GetPointer(self._caps[1], b"arrow_array")
            _ArrowArray.from_address(ap).null_count = null_count

    def __arrow_c_array__(self):
        return self._caps


# -- the numpy matrix (the buffer-protocol front-end) -------------------------


def test_numpy_dtype_matrix(rcheck):
    cases = [
        ("raw", np.array([0, 127, 255], dtype=np.uint8)),
        ("int", np.array([-1, 2, 3], dtype=np.int8)),
        ("int", np.array([-1, 2, 3], dtype=np.int16)),
        ("intpos", np.array([1, 2, 3], dtype=np.uint16)),
        ("int", np.array([-1, 2, 3], dtype=np.int32)),
        ("u32max", np.array([0, 1, 4294967295], dtype=np.uint32)),
        ("i64", np.array([-1, 2, 3], dtype=np.int64)),
        ("i64pos", np.array([1, 2, 3], dtype=np.uint64)),
        ("dbl", np.array([-1, 2, 3], dtype=np.float32)),
        ("dbl", np.array([-1.0, 2.0, 3.0], dtype=np.float64)),
        ("lgl", np.array([True, False, True], dtype=np.bool_)),
        ("cplx", np.array([1 + 2j, -3 + 0.5j], dtype=np.complex64)),
        ("cplx", np.array([1 + 2j, -3 + 0.5j], dtype=np.complex128)),
    ]
    for spec, a in cases:
        r_case(rcheck, spec, a)


def test_numpy_echo_dtypes(rcheck):
    # the echo's dtype reports the R-side wire type (R re-stages what it
    # received): int64 arrives as int64 (R integer64), bool as bool_ (an
    # NA-free R logical, the copied-read rule)
    b = r_case(rcheck, "i64", np.array([-1, 2, 3], dtype=np.int64))
    assert b.dtype == np.int64
    b = r_case(rcheck, "lgl", np.array([True, False, True]))
    assert b.dtype == np.bool_
    assert list(b) == [True, False, True]


def test_int64_exact_and_sentinel(rcheck):
    # int64 is a native wire type: values past 2^53 cross exactly, no
    # warning while no INT64_MIN rides
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = r_case(
            rcheck, "i64edge", np.array([2**53, -(2**53)], dtype=np.int64)
        )
        assert np.array_equal(b, [2**53, -(2**53)])
        b = r_case(
            rcheck,
            "i64big",
            np.array([2**53 + 1, -(2**53) - 1], dtype=np.int64),
        )
        assert np.array_equal(b, [2**53 + 1, -(2**53) - 1])
    # INT64_MIN is the missing sentinel (documented): a genuine one reads
    # as NA_integer64_ in R, and its echo warns, dtype unchanged
    with pytest.warns(UserWarning, match="to_arrow"):
        b = r_case(
            rcheck, "i64na2", np.array([2**53 + 1, -(2**63)], dtype=np.int64)
        )
    assert list(b) == [2**53 + 1, -(2**63)]
    # uint64 converts exactly through INT64_MAX: 2^53 and INT64_MAX cross
    # exact with no warning; past it warns and the lane reads NA_integer64_
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r_case(rcheck, "i64max", np.array([2**53, 2**63 - 1], dtype=np.uint64))
    with (
        pytest.warns(UserWarning, match="to_arrow"),
        pytest.warns(RuntimeWarning, match="beyond"),
    ):
        r_case(rcheck, "i64na1", np.array([2**63], dtype=np.uint64))


def test_range_warning_as_error():
    # the uint64 conversion is foreign-only (same-language channels pickle):
    # under warnings-as-errors the warning raises, but only after the write
    # half completed — nothing half-published, the channel stays consistent
    h, p = foreign_pair()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning, match="beyond"):
            h.send(np.array([2**63], dtype=np.uint64))
    assert h.send(np.array([1.0, 2.0])) is None
    assert np.array_equal(p.recv(timeout=5), [1.0, 2.0])
    p.destroy()
    h.destroy()


def test_uint64_frame_columns_convert_with_a_warning():
    # the frame policy is the container policy: in-range values cross as
    # int64, past INT64_MAX converts to the int64 NA sentinel with one
    # warning
    h, p = foreign_pair()
    t = pa.table({"a": pa.array([1, 2], type=pa.uint64())})
    assert h.send(t) is None
    got = p.recv(5)
    assert list(got.to_dict()["a"]) == [1, 2]
    t2 = pa.table({"a": pa.array([2**63], type=pa.uint64())})
    with pytest.warns(RuntimeWarning, match="beyond"):
        assert h.send(t2) is None
    got = p.recv(5)
    with pytest.warns(RuntimeWarning, match="NA_integer64_"):
        assert got.to_dict()["a"][0] == -(2**63)
    # raised as an error it rolls back: the channel stages on
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning, match="beyond"):
            h.send(t2)
    assert h.send({"ok": 1}) is None
    assert p.recv(5) == {"ok": 1}
    p.destroy()
    h.destroy()


def test_uint64_masked_null_slots_do_not_warn():
    # warning counts cover valid lanes only, even when a null lane's
    # undefined value also exceeds int64
    values = np.ones(64, dtype=np.uint64)
    values[:3] = [2**63, 2**63, 2**64 - 1]
    valid = np.ones(64, dtype=np.uint8)
    valid[1:3] = 0
    arr = pa.Array.from_buffers(
        pa.uint64(),
        64,
        [
            pa.py_buffer(np.packbits(valid, bitorder="little").tobytes()),
            pa.py_buffer(values.tobytes()),
        ],
    )
    h, p = foreign_pair()
    try:
        with pytest.warns(
            RuntimeWarning, match=r"1 uint64 value\(s\) beyond"
        ) as caught:
            assert h.send(arr) is None
        assert len(caught) == 1
        got = p.recv(5)
        assert got[:4].tolist() == [-(2**63), -(2**63), -(2**63), 1]
    finally:
        p.destroy()
        h.destroy()


def test_int32_frame_column_genuine_intmin_warns():
    # a genuine INT32_MIN in a nullable int32 column reads as NA_integer_
    # in R: the frame path raises the single path's one-warning
    # contract
    h, p = foreign_pair()
    t = pa.table({"a": pa.array([-(2**31), None], type=pa.int32())})
    with pytest.warns(RuntimeWarning, match="-2147483648"):
        assert h.send(t) is None
    p.destroy()
    h.destroy()


def test_prefixed_buffer_formats():
    # ctypes exports a '<'-prefixed format ('<i', or '<l' on Windows):
    # '='/'<' byte-order prefixes convert on foreign channels (every
    # supported platform is little-endian); '>'/'!' still decline
    h, p = foreign_pair()
    buf = (ctypes.c_int32 * 3)(7, 8, 9)
    assert memoryview(buf).format in ("<i", "<l")
    assert h.send(buf) is None
    assert list(p.recv(timeout=5)) == [7, 8, 9]
    p.destroy()
    h.destroy()


# -- Arrow import -------------------------------------------------------------


def test_arrow_import_nulls(rcheck):
    b = r_case(rcheck, "intna", pa.array([1, None, 3], type=pa.int32()))
    # the echo of an R integer with NA: float64 with the NA_real_ payload
    # (the copied-read rule), every int32 exact
    assert b.dtype == np.float64
    assert b[0] == 1 and np.isnan(b[1]) and b[2] == 3
    r_case(rcheck, "lglena", pa.array([True, None, False]))
    b = r_case(rcheck, "dblna", pa.array([1.5, None, 3.5], type=pa.float64()))
    assert np.isnan(b[1])


def test_arrow_masked_int64(rcheck):
    # values cross exactly, the null lane writes INT64_MIN (reads as
    # NA_integer64_ in R); the echo of an R int64 with NA keeps the dtype
    # and warns (the warn-only rule, .to_arrow() the NA-honest accessor)
    with pytest.warns(UserWarning, match="to_arrow"):
        b = r_case(rcheck, "i64na24", pa.array([2, None, 4], type=pa.int64()))
    assert list(b) == [2, -(2**63), 4]
    # an out-of-range valid value under a mask: exact, warns likewise
    with pytest.warns(UserWarning, match="to_arrow"):
        b = r_case(
            rcheck, "i64na2", pa.array([2**53 + 1, None], type=pa.int64())
        )
    assert list(b) == [2**53 + 1, -(2**63)]


def test_arrow_masked_intmin(rcheck):
    # a genuine INT_MIN under a mask reads as NA_integer_ in R: warn once
    with pytest.warns(RuntimeWarning, match="-2147483648"):
        b = r_case(
            rcheck, "intmin", pa.array([-2147483648, 1, None], type=pa.int32())
        )
    # the echo of the R integer (two NAs) reads float64, NaN payloads
    assert b.dtype == np.float64
    assert np.isnan(b[0]) and b[1] == 1 and np.isnan(b[2])


def test_arrow_sliced(rcheck):
    # offset != 0: an element offset into the data buffer, a bit offset
    # into the validity bitmap
    r_case(
        rcheck,
        "intpos",
        pa.array([0, 1, 2, 3, 99], type=pa.int32()).slice(1, 3),
    )
    r_case(
        rcheck,
        "intna",
        pa.array([0, 1, None, 3, 99], type=pa.int32()).slice(1, 3),
    )
    # a sliced bool: the data buffer is bit-packed too — the offset is a
    # bit offset into both bitmaps
    r_case(
        rcheck,
        "lglena",
        pa.array([False, True, None, False, True]).slice(1, 3),
    )


def test_arrow_empty(rcheck):
    r_case(rcheck, "empty_int", pa.array([], type=pa.int32()))
    r_case(rcheck, "empty_int", pa.array([1, 2, 3], type=pa.int32()).slice(3))
    r_case(rcheck, "empty_dbl", pa.array([], type=pa.float64()))


def test_arrow_date64_direct_extremes():
    day = 86400000
    max_day = (2**63 - 1) // day
    values = [0, None, day, 2000000001 * day, max_day * day, -max_day * day]
    want_days = [0, -(2**63), 1, 2000000001, max_day, -max_day]
    h, p = foreign_pair()
    try:
        assert h.send(pa.array(values, type=pa.date64())) is None
        got = p.recv(timeout=5)
        assert got.dtype == np.dtype("datetime64[D]")
        assert got.view(np.int64).tolist() == want_days
        assert (
            h.send(pa.table({"d": pa.array(values, type=pa.date64())})) is None
        )
        frame = p.recv(timeout=5)
        assert frame.to_dict()["d"].view(np.int64).tolist() == want_days
        out = pa.table(frame).column("d")
        assert out.type == pa.date64()
        assert out.cast(pa.int64()).to_pylist() == values
    finally:
        p.destroy()
        h.destroy()


def test_arrow_date64_validates_only_valid_lanes():
    day = 86400000
    values = np.array([0, 1, -day, -1], dtype=np.int64)
    arr = pa.Array.from_buffers(
        pa.date64(),
        4,
        [pa.py_buffer(bytes([0b0101])), pa.py_buffer(values.tobytes())],
    )
    h, p = foreign_pair()
    try:
        assert h.send(arr) is None
        got = p.recv(timeout=5)
        assert got.view(np.int64).tolist() == [0, -(2**63), -1, -(2**63)]
        with pytest.raises(pymizu.DeclinedError, match="non-midnight date64"):
            h.send(pa.array([day + 1], type=pa.date64()))
        with pytest.raises(pymizu.DeclinedError, match="non-midnight date64"):
            h.send(pa.table({"d": pa.array([-1], type=pa.date64())}))
    finally:
        p.destroy()
        h.destroy()


def test_arrow_null_count_unknown(rcheck):
    # null_count == -1 ("not yet computed") with a non-NULL bitmap takes
    # the masked path (pyarrow computes the count eagerly, so patch the
    # exported struct to reconstruct the shape)
    data = np.array([10, 20, 30, 40, 50], dtype=np.int32)
    arr = pa.Array.from_buffers(
        pa.int32(),
        5,
        [pa.py_buffer(bytes([0b00011111])), pa.py_buffer(data.tobytes())],
        null_count=-1,
    )
    b = r_case(rcheck, "int5", _PatchedArray(arr, null_count=-1))
    assert list(b) == [10, 20, 30, 40, 50]


def test_arrow_null_count_unknown_offset_words():
    # an offset head, two full validity words, and a shifted 62-lane tail
    arr = pa.array(
        [None if i % 11 in (0, 3, 7) else i for i in range(193)],
        type=pa.int32(),
    ).slice(3, 190)
    h, p = foreign_pair()
    try:
        assert h.send(_PatchedArray(arr, null_count=-1)) is None
        got = p.recv(5)
        expected = [-(2**31) if x is None else x for x in arr.to_pylist()]
        assert got.tolist() == expected
    finally:
        p.destroy()
        h.destroy()


def test_record_batch_foreign():
    h, p = foreign_pair()
    try:
        batch = pa.record_batch(
            [pa.array([1, 2, 3], type=pa.int32())], names=["x"]
        )
        assert h.send(batch) is None
        assert p.recv(timeout=5).to_dict()["x"].tolist() == [1, 2, 3]
    finally:
        p.destroy()
        h.destroy()


def test_record_batch_foreign_region():
    h, p = foreign_pair(caps=CAPS_U64_LESS)
    try:
        values = np.arange(100_000, dtype=np.int32)
        batch = pa.record_batch([pa.array(values)], names=["x"])
        assert h.send(batch) is None
        out = p.recv(timeout=5).to_dict()["x"]
        assert hasattr(out.base, "refcount")
        np.testing.assert_array_equal(out, values)
    finally:
        p.destroy()
        h.destroy()


def test_struct_array_foreign():
    # a struct pair is a one-batch frame, exported once
    class Counted:
        def __init__(self, inner):
            self._inner = inner
            self.calls = 0

        def __arrow_c_array__(self, requested_schema=None):
            self.calls += 1
            return self._inner.__arrow_c_array__(requested_schema)

        def __arrow_c_stream__(self, requested_schema=None):
            raise AssertionError("the pair path serves a struct")

    h, p = foreign_pair()
    try:
        s = pa.StructArray.from_arrays(
            [pa.array([1, 2, 3], type=pa.int32())], names=["x"]
        )
        assert h.send(s) is None
        assert p.recv(timeout=5).to_dict()["x"].tolist() == [1, 2, 3]
        c = Counted(s)
        assert h.send(c) is None
        assert c.calls == 1
        assert p.recv(timeout=5).to_dict()["x"].tolist() == [1, 2, 3]
    finally:
        p.destroy()
        h.destroy()


def test_nanoarrow_struct_array_foreign():
    na = pytest.importorskip("nanoarrow")
    h, p = foreign_pair()
    try:
        batch = pa.record_batch(
            [pa.array([1, 2, 3], type=pa.int32())], names=["x"]
        )
        assert h.send(na.array(batch)) is None
        assert p.recv(timeout=5).to_dict()["x"].tolist() == [1, 2, 3]
    finally:
        p.destroy()
        h.destroy()


def test_uint64_arrow_array_convert_with_a_warning():
    h, p = foreign_pair()
    try:
        a = pa.array([2**63], type=pa.uint64())
        with pytest.warns(RuntimeWarning, match="beyond"):
            assert h.send(a) is None
        assert list(p.recv(timeout=5)) == [-(2**63)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(RuntimeWarning, match="beyond"):
                h.send(a)
        assert p.recv(timeout=0) is pymizu.TIMEOUT
        assert h.send({"after": 1}) is None
        assert p.recv(timeout=5) == {"after": 1}
    finally:
        p.destroy()
        h.destroy()


def test_arrow_rejections_foreign():
    h, p = foreign_pair()
    # uint8 with nulls: RAWSXP has no NA
    with pytest.raises(TypeError, match="raw vectors have no NA"):
        h.send(pa.array([1, None], type=pa.uint8()))
    with pytest.raises(pymizu.DeclinedError, match="no portable home"):
        h.send(pa.array([[1, 2], [3]]))
    # a struct with null rows: no frame shape
    with pytest.raises(pymizu.DeclinedError, match="null struct rows"):
        h.send(pa.array([{"x": 1}, None]))
    with pytest.raises(pymizu.DeclinedError, match="no portable home"):
        h.send(pa.table({"t": pa.array([1], type=pa.time32("s"))}))
    with pytest.raises(pymizu.DeclinedError, match="no portable home"):
        h.send(pa.table({"d": pa.array([1], type=pa.decimal128(5, 2))}))
    # strings, timestamps and chunked producers cross (the stream
    # front-end): a string array as 0x0b, a timestamp as POSIXct
    assert h.send(pa.array(["a", "b"])) is None
    assert p.recv(timeout=5) == ["a", "b"]
    assert h.send(pa.chunked_array([[1, 2], [3]])) is None
    assert list(p.recv(timeout=5)) == [1, 2, 3]
    p.destroy()
    h.destroy()


def test_arrow_invalid_capsules():
    # an already-consumed struct has release == NULL (the spec's move
    # semantics): the first send consumes it, the replay rejects
    h, p = foreign_pair()
    patched = _PatchedArray(pa.array([1, 2, 3], type=pa.int32()))
    assert h.send(patched) is None
    assert list(p.recv(timeout=5)) == [1, 2, 3]
    with pytest.raises(TypeError, match="invalid Arrow"):
        h.send(patched)
    with pytest.raises(TypeError, match="invalid Arrow"):
        h.send(
            _PatchedArray(pa.array([1, 2, 3], type=pa.int32()), null_count=-2)
        )

    class Boom:
        def __arrow_c_array__(self):
            raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        h.send(Boom())
    p.destroy()
    h.destroy()


def test_arrow_probes_look_up_once():
    # the foreign send path probes each dunder exactly once per send (one
    # exception-free lookup on the interned name, no HasAttr + GetAttr
    # pair, no per-call str construction)
    class CountingStream:
        def __init__(self, inner):
            self.inner = inner
            self.lookups = []

        def __getattr__(self, name):
            self.lookups.append(name)
            return getattr(self.inner, name)

    h, p = foreign_pair()
    prod = CountingStream(
        RawArrowStream([("i", "x", [([1, 2], None)])]),  # one batch
    )
    assert h.send(prod) is None
    assert prod.lookups == ["__arrow_c_array__", "__arrow_c_stream__"]
    assert list(p.recv(timeout=5).to_dict()["x"]) == [1, 2]
    p.destroy()
    h.destroy()


def test_arrow_probe_error_propagates():
    # a lookup that raises something other than AttributeError is the
    # object claiming the interface and failing: it propagates, never a
    # swallowed decline
    class BoomStream:
        def __getattr__(self, name):
            if name == "__arrow_c_stream__":
                raise RuntimeError("boom")
            raise AttributeError(name)

    h, p = foreign_pair()
    with pytest.raises(RuntimeError, match="boom"):
        h.send(BoomStream())
    p.destroy()
    h.destroy()


def test_arrow_frame_malformed_string_offsets_decline():
    # a string column whose offsets run backwards declines at send, and
    # the handle stays usable
    bad = pa.Array.from_buffers(
        pa.string(),
        3,
        [
            None,
            pa.py_buffer(np.array([0, 5, 2, 7], dtype=np.int32).tobytes()),
            pa.py_buffer(b"abcdefg"),
        ],
    )
    h, p = foreign_pair()
    try:
        with pytest.raises(pymizu.DeclinedError, match="invalid Arrow string"):
            h.send(pa.table({"i": pa.array([1, 2, 3]), "s": bad}))
        assert h.send(pa.table({"s": pa.array(["a", "b"])})) is None
        assert p.recv(10).to_dict()["s"] == ["a", "b"]
    finally:
        p.destroy()
        h.destroy()


def test_arrow_stream_schema_failures():
    # a producer whose get_schema fails surfaces its error (or the neutral
    # one); a NULL-format schema is the export-contract decline
    h, p = foreign_pair()
    try:
        prod = RawArrowStream([("i", "x", [([1], None)])], fail="schema")
        with pytest.raises(
            pymizu.MizuError, match="Arrow export failed: boom"
        ):
            h.send(prod)
        prod = RawArrowStream(
            [("i", "x", [([1], None)])], fail="schema_silent"
        )
        with pytest.raises(pymizu.MizuError, match="unknown error"):
            h.send(prod)
        prod = RawArrowStream([("i", "x", [([1], None)])], fail="bad_schema")
        with pytest.raises(pymizu.DeclinedError, match="invalid Arrow"):
            h.send(prod)

        class BadCapsule:
            def __arrow_c_stream__(self):
                return 42

        with pytest.raises(ValueError, match="PyCapsule"):
            h.send(BadCapsule())

        # the dunder raising ImportError names the missing pyarrow
        class NoPyArrow:
            def __arrow_c_stream__(self):
                raise ImportError("No module named 'pyarrow'")

        with pytest.raises(pymizu.DeclinedError, match="needs pyarrow"):
            h.send(NoPyArrow())

        # any other exception crosses as the export's failure message
        class BadExport:
            def __arrow_c_stream__(self):
                raise RuntimeError("no stream today")

        with pytest.raises(pymizu.DeclinedError, match="no stream today"):
            h.send(BadExport())
        assert h.send(1) is None
        assert p.recv(5) == 1
    finally:
        p.destroy()
        h.destroy()


def test_arrow_array_pair_contract_violations():
    # __arrow_c_array__ must return a (schema, array) capsule pair: the
    # send fails informatively otherwise, with one call per send

    class BadPair:
        def __init__(self, result):
            self._result = result

        def __arrow_c_array__(self):
            return self._result

    class FlakyPair:
        def __init__(self, second):
            self._caps = pa.array(["a"]).__arrow_c_array__()
            self._second = second
            self._calls = 0

        def __arrow_c_array__(self):
            self._calls += 1
            return self._caps if self._calls == 1 else self._second

    class BoomArray:
        def __getattr__(self, name):
            raise RuntimeError("boom")

    h, p = foreign_pair()
    try:
        with pytest.raises(TypeError, match="capsule pair"):
            h.send(BadPair(42))
        with pytest.raises(ValueError, match="PyCapsule"):
            h.send(BadPair((None, None)))
        single = FlakyPair(42)
        assert h.send(single) is None
        assert single._calls == 1
        assert p.recv(5) == ["a"]
        with pytest.raises(RuntimeError, match="boom"):
            h.send(BoomArray())
        assert h.send(1) is None
        assert p.recv(5) == 1
    finally:
        p.destroy()
        h.destroy()


def test_chunked_string_array_spills():
    # a single-column stream past the inline budget: the 'I' value form is
    # written straight into the staged reservation
    vals = [f"v{k}" * 20 for k in range(6000)]
    h, p = foreign_pair()
    try:
        assert h.send(pa.chunked_array([vals[:3000], vals[3000:]])) is None
        assert p.recv(5) == vals
    finally:
        p.destroy()
        h.destroy()


def test_mid_size_frame_spills_by_value():
    # a frame under the zero-copy floor but past the inline budget: the
    # by-value 'I' form is written straight into the staged reservation,
    # for a full-caps peer (the size band) and a caps-short one alike
    n = 4000
    t = pa.table(
        {
            "x": pa.array(range(n), type=pa.int32()),
            "y": pa.array([k * 0.5 for k in range(n)]),
        }
    )
    for caps in (0, CAPS_U64_LESS):
        h, p = foreign_pair(caps=caps)
        try:
            assert h.send(t) is None
            d = p.recv(5).to_dict()
            assert d["x"].tolist() == list(range(n))
            assert d["y"][1:4].tolist() == [0.5, 1.0, 1.5]
        finally:
            p.destroy()
            h.destroy()


# -- the channel gate ------------------------------------------------------


def test_pool_results_keep_pickle(pool):
    # the conversion pass is channel-scoped: pool results are
    # Python-both-ends by construction and round-trip losslessly (int64
    # on the memcpy raw tier, an Arrow table on the pickle path)
    out = pool.submit(ret_int64_array).collect(timeout=30)
    assert out.dtype == np.int64
    assert list(out) == [1, 2, 3]
    out = pool.submit(ret_arrow_nulls).collect(timeout=30)
    assert out.null_count == 1
    assert out.to_pylist() == [1, None, 3]


def test_py_py_channel_exactness(echo):
    # the reader-language identity exchange: every Python<->Python channel
    # knows its peer, so non-wire dtypes keep the lossless pickle path and
    # round-trip unchanged (the conversion pass is foreign-only)
    for a in [
        np.array([True, False]),
        np.array([1, 2, 3], dtype=np.int8),
        np.array([1, 2, 3], dtype=np.uint64),
        np.array([1, 2, 3], dtype=np.float32),
        np.array([1, 2, 3], dtype=np.int64),
    ]:
        assert echo.send(a) is None
        b = echo.recv(timeout=5)
        assert b.dtype == a.dtype and np.array_equal(b, a)
    # Arrow producers pickle unchanged too
    t = pa.table({"a": [1, None, 3]})
    assert echo.send(t) is None
    assert echo.recv(timeout=5).equals(t)
    assert echo.send(pa.chunked_array([[1, 2], [3]])) is None
    assert echo.recv(timeout=5).to_pylist() == [1, 2, 3]


# -- round-trip fidelity ---------------------------------------------------


def test_na_real_echo_bit_exact(r_mizu):
    # an untouched received view re-stages as untouched bytes: the NA_real_
    # payload survives the relay (R distinguishes it from a plain NaN)
    src = """
x <- as.numeric(seq_len(40000)) + 0   # past the zc floor: a view crosses
x[2] <- NA_real_
x[3] <- NaN
mizu::mizu_send(ch, x)
y <- mizu::mizu_recv(ch, timeout = 30)
ok <- tryCatch({
  stopifnot(is.double(y), identical(y, x))
  TRUE
}, error = function(e) conditionMessage(e))
mizu::mizu_send(ch, if (isTRUE(ok)) "OK" else ok)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        v = ch.recv(timeout=30)
        assert isinstance(v, np.ndarray) and v.dtype == np.float64
        assert np.isnan(v[1]) and np.isnan(v[2])
        assert ch.send(v) is None
        assert ch.recv(timeout=30) == "OK"
    finally:
        ch.close()


def test_na_real_under_compute(r_mizu):
    # Python-side compute treats the NA sentinel as a NaN value; whether
    # the payload itself survives is platform-dependent (IEEE NaN payload
    # propagation), so R-side only is.na() is locked, not NA vs NaN
    src = """
x <- as.numeric(seq_len(40000)) + 0
x[2] <- NA_real_
mizu::mizu_send(ch, x)
y <- mizu::mizu_recv(ch, timeout = 30)
ok <- tryCatch({
  stopifnot(is.double(y), is.na(y[2]), identical(y[1], 1))
  TRUE
}, error = function(e) conditionMessage(e))
mizu::mizu_send(ch, if (isTRUE(ok)) "OK" else ok)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        v = ch.recv(timeout=30)
        with np.errstate(invalid="ignore"):
            computed = v + 0
        assert ch.send(computed) is None
        assert ch.recv(timeout=30) == "OK"
    finally:
        ch.close()


def test_logical_relay_loses_tag(r_mizu):
    # R logical exports to Python as int32 on both surfaces (Arrow bool is
    # bit-packed: no zero-copy): the tag does not survive the relay, the
    # values (0/1, INT_MIN for NA) do
    src = """
mizu::mizu_send(ch, c(TRUE, FALSE, NA))
y <- mizu::mizu_recv(ch, timeout = 30)
ok <- tryCatch({
  stopifnot(is.integer(y), identical(y, c(1L, 0L, NA_integer_)))
  TRUE
}, error = function(e) conditionMessage(e))
mizu::mizu_send(ch, if (isTRUE(ok)) "OK" else ok)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        v = ch.recv(timeout=30)
        assert v.dtype == np.int32
        assert ch.send(v) is None
        assert ch.recv(timeout=30) == "OK"
    finally:
        ch.close()


# -- Arrow export (the view's __arrow_c_array__) ---------------------------


def test_export_roundtrip(echo):
    n = past_floor(np.float64, pymizu._pymizu.MIZU_ZC_FLOOR_RAW)
    a = np.arange(n, dtype=np.float64)
    assert echo.send(a) is None
    b = echo.recv(timeout=5)
    view = _exporter(b)
    assert view is not None
    arr = pa.array(view)  # pyarrow consumes the dunder
    assert arr.type == pa.float64()
    assert len(arr) == n
    assert arr.null_count == 0
    assert arr[0].as_py() == 0.0 and arr[-1].as_py() == float(n - 1)


def test_export_types(echo):
    # one Arrow representation per wire type
    cases = [
        (
            np.arange(
                past_floor(np.float64, pymizu._pymizu.MIZU_ZC_FLOOR_RAW),
                dtype=np.float64,
            ),
            pa.float64(),
        ),
        (
            np.arange(
                past_floor(np.int32, pymizu._pymizu.MIZU_ZC_FLOOR_RAW),
                dtype=np.int32,
            ),
            pa.int32(),
        ),
        (
            bytes(range(256)) * (pymizu._pymizu.MIZU_ZC_FLOOR_RAW // 256 + 1),
            pa.uint8(),
        ),  # past the channel raw floor
    ]
    for payload, ptype in cases:
        assert echo.send(payload) is None
        view = _exporter(echo.recv(timeout=5))
        assert view is not None
        arr = pa.array(view)
        assert arr.type == ptype
        assert len(arr) * arr.type.bit_width // 8 == len(
            memoryview(payload).cast("B")
        )


def test_export_double_clean_and_na():
    # re-exports of a {0, 0} region: the clean verdict memoizes (a later
    # export skips the sentinel scan); an NA vector rebuilds its bitmap
    # per export — both stay exact. The conversion tier produces the
    # {0, 0} state Python-side (identity buffers stamp known-NA-free)
    h, p = foreign_pair()
    try:
        h.send(np.arange(100000, dtype=np.uint64))  # a clean f64 copy
        view = _exporter(p.recv(timeout=5))
        first = pa.array(view)
        second = pa.array(view)
        assert first.null_count == 0 and second.null_count == 0
        assert first.equals(second)

        b = np.arange(100000, dtype=np.uint64)
        b[::7] = 2**63  # converts to NA_real_
        with pytest.warns(RuntimeWarning, match="convert to NA"):
            h.send(b)
        view = _exporter(p.recv(timeout=5))
        first = pa.array(view)
        second = pa.array(view)
        assert first.null_count == second.null_count == 14286
        assert first.equals(second)
    finally:
        p.destroy()
        h.destroy()


def test_export_lifetime(echo):
    # the export holds its own mapping and its own zc loan: +1 on the
    # region refcount, back to baseline after the consumer releases
    a = np.arange(100000, dtype=np.float64)
    assert echo.send(a) is None
    b = echo.recv(timeout=5)
    view = _exporter(b)
    _settle_producer(echo)
    rc0 = view.refcount
    caps = view.__arrow_c_array__()
    assert view.refcount == rc0 + 1
    arr = pa.Array._import_from_c_capsule(*caps)  # consumes (moves) the pair
    del caps
    gc.collect()
    assert view.refcount == rc0 + 1  # the consumer holds the loan now
    del arr
    gc.collect()
    assert view.refcount == rc0


def test_export_unconsumed_gc(echo):
    # an export never consumed: the capsule destructors call release
    a = np.arange(100000, dtype=np.float64)
    assert echo.send(a) is None
    view = _exporter(echo.recv(timeout=5))
    _settle_producer(echo)
    rc0 = view.refcount
    caps = view.__arrow_c_array__()
    assert view.refcount == rc0 + 1
    del caps
    gc.collect()
    assert view.refcount == rc0


def test_export_outlives_view(echo):
    # the export's own mapping pins the pages after the view is gone
    a = np.arange(100000, dtype=np.float64)
    assert echo.send(a) is None
    view = _exporter(echo.recv(timeout=5))
    caps = view.__arrow_c_array__()
    del view
    gc.collect()
    arr = pa.Array._import_from_c_capsule(*caps)
    assert arr[0].as_py() == 0.0 and arr[-1].as_py() == 99999.0


def test_export_requested_schema_ignored(echo):
    # an unsupported-but-compatible request gets the default export (the
    # spec's sanctioned fallback); the requested capsule is borrowed
    a = np.arange(100000, dtype=np.float64)
    assert echo.send(a) is None
    view = _exporter(echo.recv(timeout=5))
    f32 = pa.array([1.0], type=pa.float32()).__arrow_c_array__()[0]
    arr = pa.Array._import_from_c_capsule(
        *view.__arrow_c_array__(requested_schema=f32)
    )
    assert arr.type == pa.float64()


def test_export_complex_rejected(echo):
    a = np.arange(100000, dtype=np.complex128)
    assert echo.send(a) is None
    view = _exporter(echo.recv(timeout=5))
    with pytest.raises(TypeError, match="complex"):
        view.__arrow_c_array__()


VIEW_PEER = """
import numpy as np
ch.send(np.arange(200000, dtype=np.float64))
ch.recv()  # stay alive until the test's kill lands
"""


@pytest.mark.skipif(
    os.name == "nt",
    reason="no unlink on Windows: the name resolves while a handle lives",
)
def test_view_export_after_producer_death():
    # the export's own fresh open of the region fails once a dead
    # producer's verdict unlinked the name — a clean MizuError, the view
    # itself still readable off its surviving mapping
    ch = pymizu.Channel.create(VIEW_PEER)
    view = _exporter(ch.recv(30))
    kill_and_reap(ch)
    assert view.to_numpy()[3] == 3.0
    with pytest.raises(pymizu.MizuError):
        view.__arrow_c_array__()


def test_export_r_logical_and_na(r_mizu):
    # every Arrow export of LGL is Arrow bool with a validity bitmap (the
    # bit-pack built at export); an INT with NAs exports int32 with the
    # validity bitmap built off the sentinels
    src = """
mizu::mizu_send(ch, rep(c(TRUE, FALSE, NA), length.out = 100000))
mizu::mizu_send(ch, rep(c(1L, NA), length.out = 100000))
"""
    with r_view_peer(src, r_mizu) as ch:
        view = _exporter(np.asarray(ch.recv(timeout=30)))
        arr = pa.array(view)
        assert arr.type == pa.bool_()
        assert arr[:3].to_pylist() == [True, False, None]
        assert arr.null_count == 33333
        view = _exporter(np.asarray(ch.recv(timeout=30)))
        arr = pa.array(view)
        assert arr.type == pa.int32()
        assert arr[:2].to_pylist() == [1, None]
        assert arr.null_count == 50000


def test_export_r_double_na_quiet_forms_and_nan_payload(r_mizu):
    # both NA_real_ quiet-bit forms are nulls; a non-NA NaN keeps its
    # payload and validity through the lazy scan
    src = """
na_bits <- function(quiet) {
  b <- writeBin(NA_real_, raw(), size = 8L, endian = "little")
  if (quiet) b[7] <- as.raw(0xf8)
  readBin(b, double(), n = 1L, size = 8L, endian = "little")
}
nan_payload <- readBin(
  as.raw(c(0x34, 0x12, 0, 0, 0, 0, 0xf8, 0x7f)),
  double(), n = 1L, size = 8L, endian = "little"
)
x <- as.numeric(seq_len(100000)) + 0
x[2] <- na_bits(FALSE)
x[3] <- na_bits(TRUE)
x[4] <- nan_payload
mizu::mizu_send(ch, x)
"""
    with r_view_peer(src, r_mizu) as ch:
        view = _exporter(np.asarray(ch.recv(timeout=30)))
        arr = pa.array(view)
        assert arr.type == pa.float64()
        assert arr.null_count == 2
        assert arr[1].as_py() is None and arr[2].as_py() is None
        assert np.isnan(arr[3].as_py())
        bits = np.frombuffer(arr.buffers()[1], dtype=np.uint64)
        assert bits[1:4].tolist() == [
            0x7FF00000000007A2,
            0x7FF80000000007A2,
            0x7FF8000000001234,
        ]


def test_export_r_double_attributed_na(r_mizu):
    # the layout tier's stamped section: an attributed (dim) double with
    # an NA and a NaN exports the carried bitmap, the NaN lane valid
    src = """
x <- matrix(as.numeric(seq_len(100000)) + 0, nrow = 100)
x[2] <- NA_real_
x[3] <- NaN
mizu::mizu_send(ch, x)
"""
    with r_view_peer(src, r_mizu) as ch:
        view = _exporter(ch.recv(timeout=30))
        assert view is not None
        arr = pa.array(view)
        assert arr.null_count == 1
        assert arr[1].as_py() is None
        assert np.isnan(arr[2].as_py())


def test_export_r_frame_double_column_na(r_mizu):
    # a tree-borrowed MIZL leaf: an R data.frame's double column exports
    # its carried per-column section — the NAs as nulls, the NaN valid
    src = """
df <- data.frame(x = as.numeric(seq_len(100000)) + 0)
df$x[2] <- NA_real_
df$x[3] <- NaN
mizu::mizu_send(ch, df)
"""
    with r_view_peer(src, r_mizu) as ch:
        f = ch.recv(timeout=30)
        assert isinstance(f, pymizu.Frame)
        view = _exporter(f.to_dict()["x"])
        assert view is not None
        arr = pa.array(view)
        assert arr.null_count == 1
        assert arr[1].as_py() is None
        assert np.isnan(arr[2].as_py())


def test_export_double_known_free_no_bitmap(echo):
    # a numpy send stamps {0, -1} (authoritatively null-free): genuine
    # NaN values export as values — no bitmap, no scan
    a = np.arange(100000, dtype=np.float64)
    a[1] = np.nan
    assert echo.send(a) is None
    view = _exporter(echo.recv(timeout=5))
    arr = pa.array(view)
    assert arr.type == pa.float64()
    assert arr.null_count == 0
    assert np.isnan(arr[1].as_py())


def test_uint64_frame_exact_py_py(echo):
    # every current-version peer pair crosses uint64 verbatim: the dtype,
    # the past-2^63 lanes and the nulls all exact — and silently (the
    # sentinel counts exclude verbatim columns). Past the floor the MIZL
    # region carries the marker; below it the pickle form does
    u = pa.array(
        [0, 1, 2**53 + 1, 2**63, 2**64 - 1] * 2000 + [None], type=pa.uint64()
    )
    f = pymizu.Frame.from_arrow(pa.table({"u": u}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert echo.send(f) is None
        g = echo.recv(timeout=10)
    out = pa.table(g)
    assert out.schema.field("u").type == pa.uint64()
    assert out.column("u").to_pylist() == u.to_pylist()
    small = pymizu.Frame.from_arrow(
        pa.table({"u": pa.array([2**63, None], type=pa.uint64())})
    )
    assert echo.send(small) is None
    g2 = echo.recv(timeout=5)
    assert pa.table(g2).column("u").to_pylist() == [2**63, None]


def test_uint64_frame_exact_pool_frameref(pool):
    # the FRAMEREF leaf: a Frame task argument past the floor crosses to
    # the worker as a region and the result back the same way, exact
    u = pa.array([2**63, 2**64 - 1] * 5000 + [None], type=pa.uint64())
    f = pymizu.Frame.from_arrow(pa.table({"u": u}))
    t = pool.submit(identity, f)
    g = t.collect(timeout=10)
    assert pa.table(g).column("u").to_pylist() == u.to_pylist()


def test_py_py_frame_genuine_sentinels_no_warning(echo):
    # the warnings gate: genuine INT32_MIN / INT64_MIN lanes in masked
    # columns cross to a Python peer identically — the R-semantics counts
    # are noise on a Py->Py send and stay silent
    t = pa.table(
        {
            "i": pa.array([-(2**31), None] * 10000, type=pa.int32()),
            "l": pa.array([-(2**63), None] * 10000, type=pa.int64()),
        }
    )
    f = pymizu.Frame.from_arrow(t)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert echo.send(f) is None
        g = echo.recv(timeout=10)
    out = pa.table(g)
    assert out.column("i").to_pylist()[:4] == [-(2**31), None] * 2
    assert out.column("l").to_pylist()[:4] == [-(2**63), None] * 2


def test_int64_frame_column_genuine_sentinel_warns_foreign():
    # the send-side int64 collision count (the masked walk's, genuine
    # int64 columns only): a valid INT64_MIN lane in a masked column
    # reads as NA_integer64_ in R — warned once, for the R peer
    h, p = foreign_pair(caps=CAPS_U64_LESS)
    t = pa.table({"l": pa.array([-(2**63), None] * 10000, type=pa.int64())})
    with pytest.warns(RuntimeWarning, match="NA_integer64_ in R"):
        assert h.send(t) is None
    p.destroy()
    h.destroy()


def test_int64_frame_column_sentinel_warn_as_error():
    # warnings-as-error: the masked walk's int64 collision warning raises
    # out of the send (the conversion verdict declines the write)
    h, p = foreign_pair(caps=CAPS_U64_LESS)
    t = pa.table({"l": pa.array([-(2**63), None] * 10000, type=pa.int64())})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning, match="NA_integer64_ in R"):
            h.send(t)
    p.destroy()
    h.destroy()


def test_export_polars_smoke(echo):
    pl = pytest.importorskip("polars", reason="polars not installed")
    a = np.arange(100000, dtype=np.float64)
    assert echo.send(a) is None
    view = _exporter(echo.recv(timeout=5))
    # the Arrow-array entry point for a flat producer (from_arrow builds a
    # DataFrame and demands a struct)
    s = pl.Series(view)
    assert s.len() == 100000
    assert s[0] == 0.0 and s[-1] == 99999.0


# -- map output view export ---------------------------------------------------


def test_mapview_export_roundtrip(pool):
    out = pool.map(
        scalar_double, list(range(100)), template=np.empty(1), collect="view"
    ).collect()
    arr = pa.array(out.base)
    assert arr.type == pa.float64()
    assert arr.to_pylist() == (np.arange(100) * 2.0).tolist()


def test_mapview_export_after_map_close(pool):
    handle = pool.map(
        scalar_double, list(range(100)), template=np.empty(1), collect="view"
    )
    capsule = handle.capsule
    out = handle.collect()
    pymizu._pymizu._map_close(capsule)
    arr = pa.array(_mapview(out))
    assert arr.to_pylist() == (np.arange(100) * 2.0).tolist()


def test_mapview_export_types(pool):
    for dtype, atype in (
        (np.int32, pa.int32()),
        (np.int64, pa.int64()),
        (np.uint8, pa.uint8()),
    ):
        out = pool.map(
            square,
            list(range(12)),
            template=np.empty(1, dtype=dtype),
            collect="view",
        ).collect()
        arr = pa.array(_mapview(out))
        assert arr.type == atype
        assert arr.null_count == 0
        assert arr.buffers()[0] is None  # no bitmap
        assert arr.to_pylist() == [x * x for x in range(12)]


def test_mapview_export_na(pool):
    # the in-band discipline: each NA sentinel exports as an Arrow null
    for dtype, task in (
        (np.int32, na_int),
        (np.int64, na_int64),
        (np.float64, na_real),
    ):
        out = pool.map(
            task,
            list(range(65)),
            template=np.empty(1, dtype=dtype),
            collect="view",
        ).collect()
        arr = pa.array(_mapview(out))
        assert arr.null_count == 22
        assert arr.to_pylist() == [
            None if v % 3 == 0 else v for v in range(65)
        ]


def test_mapview_export_double_clean_and_na(pool):
    # the clean verdict memoizes per view: re-exports stay exact, and an
    # NA area rebuilds its bitmap per export
    out = pool.map(
        scalar_double,
        list(range(100)),
        template=np.empty(1),
        collect="view",
    ).collect()
    view = _mapview(out)
    first = pa.array(view)
    second = pa.array(view)
    assert first.null_count == second.null_count == 0
    assert first.equals(second)

    out = pool.map(
        na_int,
        list(range(30)),
        template=np.empty(1, dtype=np.int32),
        collect="view",
    ).collect()
    view = _mapview(out)
    first = pa.array(view)
    second = pa.array(view)
    assert first.null_count == second.null_count == 10
    assert first.equals(second)


def test_mapview_export_m2_flat(pool):
    # the ruling: the export is always flat n * m, element-major — the
    # same bytes the buffer protocol view exposes
    out = pool.map(
        pair_up, list(range(50)), template=np.empty(2), collect="view"
    ).collect()
    view = _mapview(out)
    assert type(view).__name__ == "_MapOutView"
    arr = pa.array(view)
    assert arr.to_pylist() == np.frombuffer(view, dtype=np.float64).tolist()
    assert arr.to_pylist() == out.reshape(-1).tolist()


def test_mapview_export_outlives_view(pool):
    # the export's own mapping pins the pages after the view (and the map
    # context it owned) is gone
    handle = pool.map(
        scalar_double, list(range(100)), template=np.empty(1), collect="view"
    )
    capsule = handle.capsule
    before = pymizu._pymizu._map_header(capsule)["out_elt"]
    out = handle.collect()
    view = _mapview(out)
    caps = view.__arrow_c_array__()
    del view, out
    gc.collect()
    arr = pa.Array._import_from_c_capsule(*caps)
    assert arr[0].as_py() == 0.0 and arr[-1].as_py() == 198.0
    del arr, caps
    gc.collect()
    assert pymizu._pymizu._map_header(capsule)["out_elt"] == before


def test_mapview_export_unconsumed_gc(pool):
    before = set(pymizu._pymizu._debug_export_spans())
    out = pool.map(
        scalar_double, list(range(10)), template=np.empty(1), collect="view"
    ).collect()
    caps = _mapview(out).__arrow_c_array__()
    assert len(set(pymizu._pymizu._debug_export_spans()) - before) == 1
    del caps
    gc.collect()
    assert set(pymizu._pymizu._debug_export_spans()) == before


def test_mapview_export_complex_rejected(pool):
    out = pool.map(
        scalar_cplx,
        list(range(10)),
        template=np.empty(1, dtype=np.complex128),
        collect="view",
    ).collect()
    with pytest.raises(TypeError, match="complex"):
        _mapview(out).__arrow_c_array__()


def test_mapview_export_requested_schema_ignored(pool):
    out = pool.map(
        scalar_double, list(range(10)), template=np.empty(1), collect="view"
    ).collect()
    f32 = pa.array([1.0], type=pa.float32()).__arrow_c_array__()[0]
    arr = pa.Array._import_from_c_capsule(
        *_mapview(out).__arrow_c_array__(requested_schema=f32)
    )
    assert arr.type == pa.float64()


def test_mapview_export_polars_smoke(pool):
    pl = pytest.importorskip("polars", reason="polars not installed")
    out = pool.map(
        scalar_double, list(range(100)), template=np.empty(1), collect="view"
    ).collect()
    s = pl.Series(_mapview(out))
    assert s.len() == 100
    assert s[0] == 0.0 and s[-1] == 198.0


def test_view_without_numpy():
    # the no-numpy fallback: the received object is the view itself — a
    # read-only buffer exporter that also carries __arrow_c_array__ (not a
    # memoryview)
    import subprocess
    import sys

    script = r"""
import sys
sys.modules["numpy"] = None   # the import probe fails, the view stays bare
import pymizu

n = pymizu._pymizu.MIZU_ZC_FLOOR_RAW + 256
ch = pymizu.Channel.create('''
import pymizu
while True:
    x = ch.recv()
    if x is pymizu.CLOSED or x is pymizu.PEER_GONE:
        break
    ch.send(x)
''')
ch.send(
    bytes(range(256)) * (pymizu._pymizu.MIZU_ZC_FLOOR_RAW // 256 + 1)
)  # past the raw floor: a view crosses
v = ch.recv(timeout=30)
assert type(v).__name__ == "_ShmView", type(v)
mv = memoryview(v)                  # buffer-compatible
assert len(mv) == n and mv[0] == 0 and mv[-1] == 255
import pyarrow as pa
arr = pa.array(v)                   # the dunder is reachable without numpy
assert arr.type == pa.uint8() and len(arr) == n
ch.close()
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout
