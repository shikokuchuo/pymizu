"""The Frame pickle form: the packed column state the writer emits, the
list state earlier versions wrote (still read), and the rebuild's rejection
of every malformed state."""

import base64
import contextlib
import math
import pickle
import random
import struct
import sys
import warnings

import pytest

import pymizu
from pymizu import _pymizu

pa = pytest.importorskip("pyarrow", reason="pyarrow not installed")
np = pytest.importorskip("numpy", reason="numpy not installed")

R = _pymizu._frame_rebuild
MALFORMED = "malformed frame rebuild state"
NA32 = -(2**31)
NA64 = -(2**63)
NA_REAL = 0x7FF00000000007A2
NA_REAL_BYTES = struct.pack("<Q", NA_REAL)

# kind -> (struct format, null sentinel bytes); raw has no null
LANES = {
    "g": ("d", NA_REAL_BYTES),
    "i": ("i", struct.pack("<i", NA32)),
    "l": ("q", struct.pack("<q", NA64)),
    "L": ("Q", bytes(8)),
    "C": ("B", None),
    "Z": ("2d", NA_REAL_BYTES * 2),
    "b": ("i", struct.pack("<i", NA32)),
    "D": ("i", struct.pack("<i", NA32)),
    "M": ("q", struct.pack("<q", NA64)),
    "t": ("q", struct.pack("<q", NA64)),
    "T": ("q", struct.pack("<q", NA64)),
}
ELT = {k: struct.calcsize("<" + fmt) for k, (fmt, _) in LANES.items()}

# Written by the list-state writer of pymizu 0.1.2 at protocol 4: every
# column kind with a null, string row names.
GOLDEN_ALL_KINDS = """
gASVawIAAAAAAACMDnB5bWl6dS5fcHltaXp1lIwOX2ZyYW1lX3JlYnVpbGSUk5RdlCiM
AWeUjAFplIwBbJSMAUyUjAFDlIwBWpSMAWKUjAFzlIwBZJSMAW+UjAFElIwBdJSMAW6U
jAFUlGVdlChoBF2UKEc/+AAAAAAAAEd/8AAAAAAHokd/+AAAAAASNEeAAAAAAAAAAGWG
lGgFXZQoSwFOSvn///9K////f2WGlGgGXZQoigYAAAAAAAFOiggAAAAAAAAAwEsAZYaU
aAddlCiKCf//////////AE6KCQAAAAAAAACAAEsAZYaUaAhdlChLAEsBS/5L/2WGlGgJ
XZQojAhidWlsdGluc5SMB2NvbXBsZXiUk5RHP/AAAAAAAABHQAAAAAAAAACGlFKUaCBH
f/AAAAAAB6JHf/AAAAAAB6KGlFKUaCBHAAAAAAAAAABHv/gAAAAAAACGlFKUaCBHAAAA
AAAAAABHAAAAAAAAAACGlFKUZYaUaApdlCiITomIZYaUaAtdlCiMAWGUTowKaMOpbGxv
IOawtJSMAJRlhpRoDF2UKEsBTksASwFlXZQojAF4lIwCw7yUZYeUKGgMXZQoSwBLAE5L
AmVdlCiMAmxvlIwDbWlklIwCaGmUZYh0lGgOXZQoTThKTkr/////SwBlhpQoaA9dlCiK
BwBAHhgkCgZOSwBK/////2WMDUV1cm9wZS9Mb25kb26UjAF1lHSUKGgPXZQoiggVzYU9
/pyXF05LAEsBZWgvaBB0lGgRXZQoTdwFTkr+////SwBljAFtlIeUZV2UKIwCcjGUjAJy
MpSMAnIzlIwCcjSUZYeUUpQu
"""
# The same writer: integer row names as a list of ints.
GOLDEN_INT_ROW_NAMES = """
gASVawAAAAAAAACMDnB5bWl6dS5fcHltaXp1lIwOX2ZyYW1lX3JlYnVpbGSUk5RdlCiM
AWGUjAF0lGVdlCiMAWmUXZQoSwFLAksDZYaUKGgFXZQoSwBOSwVljANVVEOUjAF1lHSU
ZV2UKEsKSxRLHmWHlFKULg==
"""


def state(f):
    return f.__reduce__()[1]


def roundtrip(f):
    return pickle.loads(pickle.dumps(f, protocol=4))


def pack(kind, values):
    """The packed lanes of a list payload: a None is the kind's sentinel."""
    fmt, null = LANES[kind]
    out = bytearray()
    for v in values:
        if v is None:
            assert null is not None
            out += null
        elif kind == "Z":
            out += struct.pack("<2d", v.real, v.imag)
        elif kind == "b":
            out += struct.pack("<i", int(v))
        else:
            out += struct.pack("<" + fmt, v)
    return bytes(out)


def bitmap(values):
    """The canonical validity of a list payload."""
    out = bytearray((len(values) + 7) // 8)
    for i, v in enumerate(values):
        if v is not None:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def packed_payload(kind, values):
    """What the writer emits for a list payload of a numeric kind."""
    lanes = pack(kind, values)
    if kind == "L" and None in values:
        return (lanes, bitmap(values))
    return lanes


def string_payload(values):
    offsets = [0]
    data = bytearray()
    for value in values:
        if value is not None:
            data += value.encode()
        offsets.append(len(data))
    validity = bitmap(values) if None in values else None
    return struct.pack(f"<{len(offsets)}i", *offsets), bytes(data), validity


def same_pair():
    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(h.token)
    p.ready_set()
    assert h.ready_wait(10)
    return h, p


@contextlib.contextmanager
def region_backed(f):
    """The frame as a same-language peer receives it past the zero-copy
    floor: its columns borrow the region, which lives as long as the pair."""
    h, p = same_pair()
    try:
        assert h.send(f) is None
        g = p.recv(10)
        assert _pymizu._frame_debug(g)["region"] is not None
        yield g
    finally:
        p.destroy()
        h.destroy()


def arrow_form(f):
    """The Arrow export, NaN-comparable: a schema string and per column the
    null count and the values."""
    t = pa.table(f)

    def norm(v):
        return "nan" if isinstance(v, float) and math.isnan(v) else v

    def values(c):
        # temporal counts as integers: to_pylist() range-checks them
        if pa.types.is_temporal(c.type):
            c = c.cast(
                pa.int32() if pa.types.is_date32(c.type) else pa.int64()
            )
        return [norm(v) for v in c.to_pylist()]

    return str(t.schema), [(c.null_count, values(c)) for c in t.columns]


def assert_same(got, want, arrow=True):
    """Two frames agree in their packed state (lane bits included), row
    names, metadata and Arrow export."""
    assert got.names == want.names
    assert state(got)[:2] == state(want)[:2]
    rn_got, rn_want = got.row_names, want.row_names
    assert type(rn_got) is type(rn_want)
    if isinstance(rn_want, np.ndarray):
        assert rn_got.dtype == rn_want.dtype
        assert rn_got.tolist() == rn_want.tolist()
    else:
        assert rn_got == rn_want
    dbg_got, dbg_want = _pymizu._frame_debug(got), _pymizu._frame_debug(want)
    for key in ("adopted", "units", "hold_refs", "region"):
        assert dbg_got[key] == dbg_want[key], key
    if arrow:
        assert arrow_form(got) == arrow_form(want)


# Shared and compatibility ----------------------------------------------------


def test_golden_list_state_pickle_loads():
    f = pickle.loads(base64.b64decode(GOLDEN_ALL_KINDS))
    assert f.names == tuple("gilLCZbsdoDtnT")
    assert f.row_names == ["r1", "r2", "r3", "r4"]
    assert len(f) == 4
    names, columns, rn = state(f)
    assert rn == ["r1", "r2", "r3", "r4"]
    by = dict(zip(names, columns, strict=True))
    assert by["g"] == (
        "g",
        struct.pack(
            "<4Q",
            0x3FF8000000000000,
            NA_REAL,
            0x7FF8000000001234,
            0x8000000000000000,
        ),
    )
    assert by["i"] == ("i", struct.pack("<4i", 1, NA32, -7, 2**31 - 1))
    assert by["l"] == ("l", struct.pack("<4q", 2**40, NA64, -(2**62), 0))
    assert by["L"] == (
        "L",
        (struct.pack("<4Q", 2**64 - 1, 0, 2**63, 0), b"\r"),
    )
    assert by["C"] == ("C", bytes([0, 1, 254, 255]))
    assert by["Z"] == (
        "Z",
        struct.pack("<2d", 1, 2)
        + NA_REAL_BYTES * 2
        + struct.pack("<4d", 0.0, -1.5, 0, 0),
    )
    assert by["b"] == ("b", struct.pack("<4i", 1, NA32, 0, 1))
    assert by["s"] == ("s", string_payload(["a", None, "héllo 水", ""]))
    assert by["d"] == (
        "d",
        pack("i", [1, None, 0, 1]),
        ["x", "ü"],
    )
    assert by["o"] == (
        "d",
        pack("i", [0, 0, None, 2]),
        ["lo", "mid", "hi"],
        True,
    )
    assert by["D"] == ("D", struct.pack("<4i", 19000, NA32, -1, 0))
    assert by["t"] == (
        "t",
        struct.pack("<4q", 1700000000000000, NA64, 0, -1),
        "Europe/London",
        "u",
    )
    assert by["n"] == (
        "t",
        struct.pack("<4q", 1700000000123456789, NA64, 0, 1),
        "",
        "n",
    )
    assert by["T"] == ("T", struct.pack("<4q", 1500, NA64, -2, 0), "m")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = f.to_dict()
    assert d["s"] == ["a", None, "héllo 水", ""]
    assert d["d"] == ["ü", None, "x", "ü"]
    assert d["o"] == ["lo", "lo", None, "hi"]
    assert d["t"][0] == np.datetime64(1700000000000000, "us")
    assert d["n"][0] == np.datetime64(1700000000123456789, "ns")
    assert np.isnat(d["T"][1]) and d["T"][0] == np.timedelta64(1500, "ms")
    assert_same(roundtrip(f), f, arrow=False)


def test_golden_list_state_int_row_names():
    f = pickle.loads(base64.b64decode(GOLDEN_INT_ROW_NAMES))
    assert f.names == ("a", "t")
    assert f.row_names.dtype == np.int32
    assert f.row_names.tolist() == [10, 20, 30]
    assert state(f) == (
        ["a", "t"],
        [
            ("i", struct.pack("<3i", 1, 2, 3)),
            ("t", struct.pack("<3q", 0, NA64, 5), "UTC", "u"),
        ],
        struct.pack("<3i", 10, 20, 30),
    )
    assert_same(roundtrip(f), f)


def test_mixed_packed_and_list_states_rebuild():
    want = R(
        ["a", "b", "s", "d", "u"],
        [
            ("i", [1, None, 3]),
            ("i", [4, 5, None]),
            ("s", ["x", None, "z"]),
            ("d", [0, None, 1], ["p", "q"]),
            ("L", [7, None, 9]),
        ],
        [1, 2, 3],
    )
    got = R(
        ["a", "b", "s", "d", "u"],
        [
            ("i", pack("i", [1, None, 3])),
            ("i", [4, 5, None]),
            ("s", string_payload(["x", None, "z"])),
            ("d", pack("i", [0, None, 1]), ["p", "q"]),
            ("L", [7, None, 9]),
        ],
        struct.pack("<3i", 1, 2, 3),
    )
    assert_same(got, want)
    got = R(
        ["s", "a"], [("s", ["x", "y"]), ("i", pack("i", [1, 2]))], ["r", "q"]
    )
    assert got.to_dict()["a"].tolist() == [1, 2]
    assert got.row_names == ["r", "q"]


# Strings and factors ---------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        ["a", None, "héllo 水", ""],
        ["a", "héllo 水", ""],
        [None, None, None],
        ["水"],
        [],
    ],
)
def test_string_packed_round_trip(values):
    f = R(["s"], [("s", values)], None)
    assert state(f)[1] == [("s", string_payload(values))]
    assert_same(roundtrip(f), f)
    assert_same(R(*state(f)), f)


@pytest.mark.parametrize(
    "codes,levels,ordered",
    [
        ([1, None, 0, 1], ["x", "ü"], False),
        ([0, 1, 2], ["lo", "mid", "hi"], True),
        ([None, None], [], False),
        ([0], ["水"], False),
        ([], ["unused"], False),
    ],
)
def test_factor_packed_round_trip(codes, levels, ordered):
    column = ("d", codes, levels, *((True,) if ordered else ()))
    f = R(["d"], [column], None)
    want = ("d", pack("i", codes), levels, *((True,) if ordered else ()))
    assert state(f)[1] == [want]
    assert_same(roundtrip(f), f)
    assert_same(R(*state(f)), f)


def test_high_cardinality_factor_round_trip():
    levels = [f"level-{k}-水" for k in range(3000)]
    codes = [k % len(levels) for k in range(10000)]
    f = R(["d"], [("d", codes, levels)], None)
    g = roundtrip(f)
    assert state(g) == state(f)
    assert g.to_dict()["d"] == [levels[k] for k in codes]


def test_packed_string_all_valid_bitmap_is_discarded():
    for payload, want in [
        ((struct.pack("<i", 0), b"", b""), (struct.pack("<i", 0), b"", None)),
        (
            (struct.pack("<2i", 0, 1), b"a", b"\x01"),
            (struct.pack("<2i", 0, 1), b"a", None),
        ),
    ]:
        f = R(["s"], [("s", payload)], None)
        assert state(f)[1] == [("s", want)]
        assert _pymizu._frame_debug(f)["known_free"] == (True,)


def test_packed_payloads_keep_no_bytes_alive():
    payloads = [string_payload(["a", None, "水"]), pack("i", [0, None, 2])]
    held = (*payloads[0], payloads[1])
    before = [sys.getrefcount(x) for x in held]
    f = R(
        ["s", "d"],
        [("s", payloads[0]), ("d", payloads[1], ["a", "b", "c"])],
        None,
    )
    assert [sys.getrefcount(x) for x in held] == before
    assert f.to_dict() == {"s": ["a", None, "水"], "d": ["a", None, "c"]}


# Numeric columns and integer row names ---------------------------------------

# kind -> (values with a null at lane 1, the aux forms)
NUMERIC = {
    "g": ([1.5, None, -0.0, math.inf, 3.25], [()]),
    "i": ([1, None, -7, 2**31 - 1, 0], [()]),
    "l": ([2**40, None, -(2**62), 0, 5], [()]),
    "L": ([2**64 - 1, None, 2**63, 0, 11], [()]),
    "Z": ([1 + 2j, None, complex(0.0, -1.5), 0j, 2j], [()]),
    "b": ([True, None, False, True, False], [()]),
    "D": ([19000, None, -1, 0, 7], [()]),
    "M": (
        [
            106751991167 * 86400000,
            None,
            -106751991167 * 86400000,
            0,
            2000000001 * 86400000,
        ],
        [()],
    ),
    "t": (
        [1700000000000000, None, 0, -1, 9],
        [("UTC", "s"), ("", "m"), ("Europe/London", "u"), ("", "n")],
    ),
    "T": ([1500, None, -2, 0, 4], [("s",), ("m",), ("u",), ("n",)]),
}


def numeric_cases():
    for kind, (values, auxes) in NUMERIC.items():
        full = [values[0] if v is None else v for v in values]
        for aux in auxes:
            yield kind, values, aux
            yield kind, full, aux
            yield kind, [None] * 3, aux  # all null
            yield kind, values[:1], aux  # one row
            yield kind, [], aux  # zero rows
    yield "C", [0, 1, 254, 255], ()  # raw: null-free only
    yield "C", [7], ()
    yield "C", [], ()


@pytest.mark.parametrize(
    "kind,values,aux",
    list(numeric_cases()),
    ids=lambda v: None if isinstance(v, list) else str(v),
)
def test_numeric_packed_round_trip(kind, values, aux):
    f = R(["x"], [(kind, values, *aux)], None)
    names, columns, rn = state(f)
    assert (names, rn) == (["x"], None)
    assert columns == [(kind, packed_payload(kind, values), *aux)]
    g = roundtrip(f)
    assert_same(g, f, arrow=kind != "Z")
    assert_same(R(*state(f)), f, arrow=kind != "Z")
    assert len(g) == len(values)
    if kind == "L":
        assert _pymizu._frame_debug(g)["known_free"] == (None not in values,)


def test_float_na_and_nan_bit_patterns():
    bits = [
        NA_REAL,  # R's NA_real_
        0x7FF80000000007A2,  # its quiet form
        0x7FF8000000001234,  # a payload NaN
        0xFFF8000000000000,  # a negative NaN
        0x3FF0000000000000,
    ]
    lanes = struct.pack("<5Q", *bits)
    values = np.frombuffer(lanes, dtype=np.float64)
    f = pymizu.Frame.from_arrow(pa.table({"x": pa.array(values)}))
    assert _pymizu._frame_debug(f)["adopted"] == (True,)
    assert state(f)[1] == [("g", lanes)]
    assert state(roundtrip(f))[1] == [("g", lanes)]
    assert state(R(["x"], [("g", lanes)], None))[1] == [("g", lanes)]
    # a bitmap-null lane that holds a NaN
    arr = pa.Array.from_buffers(
        pa.float64(), 5, [pa.py_buffer(b"\xfb"), pa.py_buffer(lanes)]
    )
    f = pymizu.Frame.from_arrow(pa.table({"x": arr}))
    assert _pymizu._frame_debug(f)["adopted"] == (True,)
    want = struct.pack("<5Q", *bits[:2], NA_REAL, *bits[3:])
    assert state(f)[1] == [("g", want)]
    assert state(roundtrip(f))[1] == [("g", want)]
    assert pa.table(roundtrip(f)).column("x").null_count == 3


def test_complex_nulls_and_nans():
    nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000001234))[0]
    lanes = (
        struct.pack("<2d", 1.0, nan)
        + NA_REAL_BYTES * 2
        + struct.pack("<2d", nan, -2.0)
    )
    f = R(["z"], [("Z", [complex(1.0, nan), None, complex(nan, -2.0)])], None)
    assert state(f)[1] == [("Z", lanes)]
    g = roundtrip(f)
    assert state(g)[1] == [("Z", lanes)]
    d = g.to_dict()["z"]
    assert d[0].real == 1.0 and math.isnan(d[0].imag)
    assert math.isnan(d[1].real) and math.isnan(d[1].imag)


def u64_array(lanes, valid, n):
    return pa.Array.from_buffers(
        pa.uint64(), n, [pa.py_buffer(valid), pa.py_buffer(lanes)]
    )


def test_nullable_uint64_null_lanes_and_bitmap_padding():
    # null lanes 1 and 9 hold bytes; the source bitmap's padding is set
    n = 10
    vals = [2**64 - 1 - k for k in range(n)]
    lanes = struct.pack(f"<{n}Q", *vals)
    valid = bytes([0b11111101, 0b11111101])
    f = pymizu.Frame.from_arrow(pa.table({"u": u64_array(lanes, valid, n)}))
    assert _pymizu._frame_debug(f)["adopted"] == (True,)
    want = [None if k in (1, 9) else v for k, v in enumerate(vals)]
    assert state(f)[1] == [("L", (pack("L", want), bytes([0xFD, 0x01])))]
    g = roundtrip(f)
    assert_same(g, R(["u"], [("L", want)], None))
    assert pa.table(g).column("u").to_pylist() == want
    h = R(["u"], [("L", (lanes, bytes([0xFD, 0x01])))], None)
    assert_same(h, g)
    # an all-valid bitmap
    k = R(["u"], [("L", (lanes, bytes([0xFF, 0x03])))], None)
    assert state(k)[1] == [("L", lanes)]
    assert _pymizu._frame_debug(k)["known_free"] == (True,)
    assert state(R(["u"], [("L", (b"", b""))], None))[1] == [("L", b"")]
    full = pymizu.Frame.from_arrow(
        pa.table({"u": u64_array(lanes, b"\xff\xff", n)})
    )
    assert state(full)[1] == [("L", lanes)]


def adopted_table(n=40):
    def maybe(v, k):
        return None if k % 5 == 1 else v

    return pa.table(
        {
            "g": pa.array([maybe(k * 0.5, k) for k in range(n)]),
            "i": pa.array([maybe(k, k) for k in range(n)], type=pa.int32()),
            "l": pa.array([maybe(k, k) for k in range(n)], type=pa.int64()),
            "L": pa.array(
                [maybe(2**63 + k, k) for k in range(n)], type=pa.uint64()
            ),
            "C": pa.array([k % 256 for k in range(n)], type=pa.uint8()),
            "b": pa.array([maybe(k % 3 == 0, k) for k in range(n)]),
            "D": pa.array([maybe(k, k) for k in range(n)], type=pa.date32()),
            "M": pa.array(
                [maybe(k * 86400000, k) for k in range(n)], type=pa.date64()
            ),
            "ts": pa.array(
                [maybe(k, k) for k in range(n)], type=pa.timestamp("s")
            ),
            "tm": pa.array(
                [maybe(k, k) for k in range(n)],
                type=pa.timestamp("ms", tz="UTC"),
            ),
            "tu": pa.array(
                [maybe(k, k) for k in range(n)],
                type=pa.timestamp("us", tz="Europe/London"),
            ),
            "tn": pa.array(
                [maybe(k, k) for k in range(n)], type=pa.timestamp("ns")
            ),
            "T": pa.array(
                [maybe(k, k) for k in range(n)], type=pa.duration("ms")
            ),
        }
    )


def list_twin(t):
    """The frame the list state of an Arrow table's values rebuilds to."""
    kinds = {
        "double": "g",
        "int32": "i",
        "int64": "l",
        "uint64": "L",
        "uint8": "C",
        "bool": "b",
        "date32[day]": "D",
        "date64[ms]": "M",
    }
    columns = []
    for name in t.column_names:
        col = t.column(name)
        ty = col.type
        if pa.types.is_timestamp(ty):
            vals = col.cast(pa.int64()).to_pylist()
            columns.append(("t", vals, ty.tz or "", ty.unit[0]))
        elif pa.types.is_duration(ty):
            columns.append(("T", col.cast(pa.int64()).to_pylist(), ty.unit[0]))
        elif pa.types.is_date32(ty):
            columns.append(("D", col.cast(pa.int32()).to_pylist()))
        elif pa.types.is_date64(ty):
            columns.append(("M", col.cast(pa.int64()).to_pylist()))
        else:
            columns.append((kinds[str(ty)], col.to_pylist()))
    return R(list(t.column_names), columns, None)


def test_adopted_numeric_columns_round_trip():
    t = adopted_table()
    f = pymizu.Frame.from_arrow(t)
    adopted = dict(
        zip(f.names, _pymizu._frame_debug(f)["adopted"], strict=True)
    )
    assert all(
        adopted[k] for k in ("g", "i", "l", "L", "C", "D", "M", "tn", "T")
    )
    assert_same(roundtrip(f), list_twin(t))


def test_adopted_null_lanes_take_the_sentinel():
    n = 9
    valid = bytes([0b01101101, 0xFF])  # nonzero padding past lane 8
    nulls = [k for k in range(n) if not (valid[k >> 3] >> (k & 7)) & 1]
    assert nulls == [1, 4, 7]
    for ty, kind, fmt in (
        (pa.float64(), "g", "d"),
        (pa.int32(), "i", "i"),
        (pa.int64(), "l", "q"),
        (pa.date32(), "D", "i"),
        (pa.date64(), "M", "q"),
        (pa.timestamp("us"), "t", "q"),
        (pa.duration("ns"), "T", "q"),
    ):
        step = 86400000 if kind == "M" else 1
        vals = [(k + 1) * step for k in range(n)]
        lanes = struct.pack(f"<{n}{fmt}", *vals)
        arr = pa.Array.from_buffers(
            ty, n, [pa.py_buffer(valid), pa.py_buffer(lanes)]
        )
        f = pymizu.Frame.from_arrow(pa.table({"x": arr}))
        assert _pymizu._frame_debug(f)["adopted"] == (True,)
        want = [None if k in nulls else v for k, v in enumerate(vals)]
        assert state(f)[1][0][1] == pack(kind, want), kind
        g = roundtrip(f)
        assert pa.table(g).column("x").null_count == 3
        assert state(g)[1][0][1] == pack(kind, want)


def test_adopted_strings_compact_null_spans_and_bitmap_padding():
    n = 9
    valid = bytes([0b01101101, 0xFF])
    nulls = [k for k in range(n) if not (valid[k >> 3] >> (k & 7)) & 1]
    offsets = struct.pack(f"<{n + 1}i", *range(n + 1))
    data = bytearray(b"a" * n)
    for k in nulls:
        data[k] = 0xFF
    arr = pa.Array.from_buffers(
        pa.string(),
        n,
        [pa.py_buffer(valid), pa.py_buffer(offsets), pa.py_buffer(data)],
    )
    f = pymizu.Frame.from_arrow(pa.table({"s": arr}))
    assert _pymizu._frame_debug(f)["adopted"] == (True,)
    want = [None if k in nulls else "a" for k in range(n)]
    assert state(f)[1] == [("s", string_payload(want))]
    g = roundtrip(f)
    assert g.to_dict()["s"] == want
    assert state(g) == state(f)


def test_adopted_string_offsets_rechecked_when_pickling():
    offsets = bytearray(struct.pack("<3i", 0, 1, 2))
    arr = pa.Array.from_buffers(
        pa.string(), 2, [None, pa.py_buffer(offsets), pa.py_buffer(b"ab")]
    )
    f = pymizu.Frame.from_arrow(pa.table({"s": arr}))
    assert _pymizu._frame_debug(f)["adopted"] == (True,)
    offsets[-4:] = struct.pack("<i", 3)
    with pytest.raises(
        pymizu.MizuError, match="invalid string data in shared region"
    ):
        pickle.dumps(f, protocol=4)


def test_adopted_factor_bitmap_nulls():
    n = 9
    valid = bytes([0b01101101, 0xFF])
    nulls = [k for k in range(n) if not (valid[k >> 3] >> (k & 7)) & 1]
    codes = [99 if k in nulls else k % 3 for k in range(n)]
    lanes = struct.pack(f"<{n}i", *codes)
    indices = pa.Array.from_buffers(
        pa.int32(), n, [pa.py_buffer(valid), pa.py_buffer(lanes)]
    )
    levels = ["lo", "mid", "hi"]
    arr = pa.DictionaryArray.from_arrays(indices, pa.array(levels))
    f = pymizu.Frame.from_arrow(pa.table({"d": arr}))
    want = [None if k in nulls else codes[k] for k in range(n)]
    assert state(f)[1] == [("d", pack("i", want), levels)]
    g = roundtrip(f)
    assert state(g) == state(f)
    assert g.to_dict()["d"] == [None if v is None else levels[v] for v in want]


@pytest.mark.parametrize("nulls", [False, True], ids=["null-free", "nulls"])
def test_region_backed_string_and_factor_columns_round_trip(nulls):
    n = max(20000, 2 * _pymizu.MIZU_ZC_FLOOR // 8)
    strings = [
        None if nulls and k % 7 == 0 else f"s{k % 100}" for k in range(n)
    ]
    codes = [None if nulls and k % 5 == 0 else k % 3 for k in range(n)]
    levels = ["lo", "mid", "hi"]
    arr = pa.DictionaryArray.from_arrays(
        pa.array(codes, type=pa.int32()), pa.array(levels)
    )
    f = pymizu.Frame.from_arrow(pa.table({"s": strings, "d": arr}))
    with region_backed(f) as region:
        g = roundtrip(region)
    assert state(g)[1] == [
        ("s", string_payload(strings)),
        ("d", pack("i", codes), levels),
    ]
    assert g.to_dict()["s"] == strings
    assert g.to_dict()["d"] == [
        None if k is None else levels[k] for k in codes
    ]


def test_region_backed_numeric_columns_round_trip():
    n = max(20000, 2 * _pymizu.MIZU_ZC_FLOOR // 8)
    t = adopted_table(n)
    with region_backed(pymizu.Frame.from_arrow(t)) as f:
        g = roundtrip(f)
        # the crossing rescales second and millisecond columns: the twin is
        # the received frame's own Arrow export
        twin = list_twin(pa.table(f))
    dbg = _pymizu._frame_debug(g)
    assert dbg["region"] is None and not any(dbg["adopted"])
    assert_same(g, twin)


def test_rebuild_keeps_no_payload():
    lanes, vals, valid = pack("i", [1, 2, 3]), pack("L", [4, 5, 6]), b"\x05"
    rn = struct.pack("<3i", 7, 8, 9)
    held = (lanes, vals, valid, rn)
    before = [sys.getrefcount(x) for x in held]
    f = R(["a", "u"], [("i", lanes), ("L", (vals, valid))], rn)
    assert [sys.getrefcount(x) for x in held] == before
    assert state(f)[1][1] == ("L", (pack("L", [4, None, 6]), valid))


def test_logical_values_normalize():
    f = R(["b"], [("b", [True, None, False])], None)
    assert state(f)[1] == [("b", struct.pack("<3i", 1, NA32, 0))]
    for bad in (2, -1, 255, NA32 + 1):
        with pytest.raises(ValueError, match=MALFORMED):
            R(["b"], [("b", struct.pack("<2i", 1, bad))], None)


def test_integer_row_names_pack():
    f = R(["a"], [("i", [1, 2, 3])], [10, -20, 30])
    assert state(f)[2] == struct.pack("<3i", 10, -20, 30)
    g = roundtrip(f)
    assert g.row_names.dtype == np.int32
    assert g.row_names.tolist() == [10, -20, 30]
    payload = struct.pack("<3i", 7, 8, 9)
    h = R(["a"], [("i", [1, 2, 3])], payload)
    assert h.row_names.flags.owndata and h.row_names.flags.writeable
    assert h.row_names.tolist() == [7, 8, 9]
    z = R(["a"], [("i", [])], b"")
    assert z.row_names.dtype == np.int32 and len(z.row_names) == 0
    assert state(roundtrip(z))[2] == b""
    assert state(R(["a"], [("i", [1])], ["r"]))[2] == ["r"]
    assert state(R(["a"], [("i", [1])], None))[2] is None


def mutate(arr, attr, value):
    """An in-place change to a Frame's live row-names array. numpy has
    deprecated these setters: skip once it removes one."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            setattr(arr, attr, value)
    except (AttributeError, TypeError) as exc:  # pragma: no cover
        pytest.skip(f"numpy no longer sets {attr} in place: {exc}")


def test_integer_row_names_emit_validates_the_buffer():
    def frame():
        return R(["a"], [("i", [1, 2, 3, 4])], [10, 20, 30, 40])

    match = "row_names are not int32"
    f = frame()
    mutate(f.row_names, "dtype", np.float32)  # a wrong dtype
    with pytest.raises(pymizu.MizuError, match=match):
        f.__reduce__()
    f = frame()
    mutate(f.row_names, "dtype", np.uint8)  # the bytes, but not int32 lanes
    with pytest.raises(pymizu.MizuError, match=match):
        f.__reduce__()
    f = frame()
    mutate(f.row_names, "shape", (2, 2))  # two dimensions
    with pytest.raises(pymizu.MizuError, match=match):
        f.__reduce__()
    f = frame()
    f.row_names.resize(3, refcheck=False)  # not the row count
    with pytest.raises(pymizu.MizuError, match=match):
        f.__reduce__()
    f = frame()
    mutate(f.row_names, "shape", (2, 2))
    mutate(f.row_names, "strides", (4, 8))  # not C-contiguous
    with pytest.raises((BufferError, ValueError), match="contiguous"):
        f.__reduce__()
    with pytest.raises((BufferError, ValueError), match="contiguous"):
        pickle.dumps(f, protocol=4)


def packed_malformed_states():
    i2 = pack("i", [1, 2])
    L3 = pack("L", [1, 2, 3])
    return [
        # a buffer that is not whole lanes
        (["a"], [("i", b"\0" * 5)], None),
        (["a"], [("g", b"\0" * 7)], None),
        (["a"], [("l", b"\0" * 9)], None),
        (["a"], [("L", b"\0" * 12)], None),
        (["a"], [("Z", b"\0" * 17)], None),
        (["a"], [("Z", b"\0" * 8)], None),
        (["a"], [("b", b"\0" * 2)], None),
        (["a"], [("D", b"\0" * 3)], None),
        (["a"], [("M", b"\0" * 4)], None),
        (["a"], [("M", struct.pack("<q", 1))], None),
        (["a"], [("M", struct.pack("<2q", 86400000, -1))], None),
        (["a"], [("t", b"\0" * 4, "UTC", "u")], None),
        (["a"], [("T", b"\0" * 12, "s")], None),
        # row counts that disagree, in either order and across forms
        (["a", "b"], [("i", i2), ("i", pack("i", [1]))], None),
        (["a", "b"], [("i", i2), ("i", pack("i", [1, 2, 3]))], None),
        (["a", "b"], [("i", i2), ("g", pack("g", [1.0]))], None),
        (["a", "b"], [("i", i2), ("i", [1])], None),
        (["a", "b"], [("i", [1, 2, 3]), ("i", i2)], None),
        (["a", "b"], [("i", i2), ("C", b"\0")], None),
        (["a", "b"], [("i", b""), ("i", i2)], None),
        (["a", "b"], [("i", i2), ("i", b"")], None),
        # a logical lane that is not 0, 1 or the sentinel
        (["a"], [("b", struct.pack("<2i", 0, 2))], None),
        (["a"], [("b", struct.pack("<2i", -1, 1))], None),
        # the uint64 pair: arity, component types, bitmap length, padding
        (["a"], [("L", (L3,))], None),
        (["a"], [("L", (L3, b"\x07", b""))], None),
        (["a"], [("L", ())], None),
        (["a"], [("L", (L3, None))], None),
        (["a"], [("L", (L3, [1, 1, 1]))], None),
        (["a"], [("L", ([1, 2, 3], b"\x07"))], None),
        (["a"], [("L", (L3, bytearray(b"\x07")))], None),
        (["a"], [("L", (L3, b""))], None),
        (["a"], [("L", (L3, b"\x07\x00"))], None),
        (["a"], [("L", (pack("L", [0] * 9), b"\xff"))], None),
        (["a"], [("L", (pack("L", [0] * 8), b"\xff\x00"))], None),
        (["a"], [("L", (L3, b"\x0d"))], None),  # a padding bit set
        (["a"], [("L", (L3, b"\x87"))], None),
        (["a"], [("L", (b"", b"\x00"))], None),  # zero rows, a bitmap byte
        (["a"], [("L", (b"\0" * 12, b"\x01"))], None),
        (["a", "b"], [("i", i2), ("L", (L3, b"\x05"))], None),
        # only uint64 pairs up, and only a list or bytes is a payload
        (["a"], [("i", (i2, b"\x03"))], None),
        (["a"], [("g", (pack("g", [1.0]), b"\x01"))], None),
        (["a"], [("C", (b"\x01", b"\x01"))], None),
        (["a"], [("i", bytearray(i2))], None),
        (["a"], [("i", memoryview(i2))], None),
        (["a"], [("i", "ab")], None),
        (["a"], [("i", None)], None),
        (["a"], [("i", 4)], None),
        (["a"], [("i", {})], None),
        # packed columns reject components beyond their aux positions
        (["a"], [("i", i2, "extra")], None),
        (["a"], [("t", pack("t", [0]), "UTC", "u", "extra")], None),
        (["a"], [("T", pack("T", [0]), "u", "extra")], None),
        # temporal aux is validated on the packed form too
        (["a"], [("t", pack("t", [0]), "UTC", "X")], None),
        (["a"], [("t", pack("t", [0]), "UTC", "us")], None),
        (["a"], [("t", pack("t", [0]), "bad\udce9tz", "u")], None),
        (["a"], [("T", pack("T", [0]), 7)], None),
        # packed strings: shape, offset geometry, UTF-8 and validity
        (["a"], [("s", ())], None),
        (["a"], [("s", (struct.pack("<2i", 0, 0), b""))], None),
        (["a"], [("s", (struct.pack("<i", 0), b"", None, b""))], None),
        (["a"], [("s", ([0, 0], b"", None))], None),
        (["a"], [("s", (struct.pack("<i", 0), bytearray(), None))], None),
        (["a"], [("s", (struct.pack("<i", 0), b"", bytearray()))], None),
        (["a"], [("s", (b"", b"", None))], None),
        (["a"], [("s", (b"\0" * 5, b"", None))], None),
        (["a"], [("s", (struct.pack("<2i", 1, 1), b"", None))], None),
        (["a"], [("s", (struct.pack("<2i", -1, 0), b"", None))], None),
        (["a"], [("s", (struct.pack("<3i", 0, 2, 1), b"aa", None))], None),
        (["a"], [("s", (struct.pack("<2i", 0, 2), b"a", None))], None),
        (["a"], [("s", (struct.pack("<2i", 0, 0), b"a", None))], None),
        (["a"], [("s", (struct.pack("<2i", 0, 1), b"\xff", None))], None),
        (
            ["a"],
            [("s", (struct.pack("<3i", 0, 1, 3), "水".encode(), None))],
            None,
        ),
        (["a"], [("s", (struct.pack("<2i", 0, 1), b"a", b"\0"))], None),
        (
            ["a"],
            [("s", (struct.pack("<3i", 0, 0, 1), b"\xff", b"\x01"))],
            None,
        ),
        (["a"], [("s", (struct.pack("<2i", 0, 1), b"a", b""))], None),
        (["a"], [("s", (struct.pack("<2i", 0, 1), b"a", b"\x81"))], None),
        (["a"], [("s", (struct.pack("<i", 0), b"", b"\0"))], None),
        (["a"], [("s", (struct.pack("<i", 0), b"a", None))], None),
        (["a", "b"], [("i", i2), ("s", string_payload(["x"]))], None),
        # packed factors: codes, levels and auxiliaries
        (["a"], [("d", b"\0" * 5, ["x"])], None),
        (["a"], [("d", pack("i", [0]))], None),
        (["a"], [("d", pack("i", [0]), None)], None),
        (["a"], [("d", pack("i", [0]), ("x",))], None),
        (["a"], [("d", pack("i", [0]), [1])], None),
        (["a"], [("d", pack("i", [0]), ["bad\udce9"])], None),
        (["a"], [("d", pack("i", [1]), ["x"])], None),
        (["a"], [("d", pack("i", [-1]), ["x"])], None),
        (["a"], [("d", pack("i", [0]), [])], None),
        (["a"], [("d", bytearray(pack("i", [0])), ["x"])], None),
        (["a"], [("d", pack("i", [0]), ["x"], False, "extra")], None),
        (["a", "b"], [("i", i2), ("d", pack("i", [0]), ["x"])], None),
        # packed integer row names: whole int32 lanes of the row count
        (["a"], [("i", i2)], b"\0" * 7),
        (["a"], [("i", i2)], b"\0" * 9),
        (["a"], [("i", i2)], b"\0" * 4),
        (["a"], [("i", i2)], b"\0" * 12),
        (["a"], [("i", i2)], b""),
        (["a"], [("i", b"")], b"\0" * 4),
        (["a"], [("i", i2)], bytearray(8)),
        (["a"], [("i", i2)], (1, 2)),
        # names are still checked
        (["a", "a"], [("i", i2), ("i", i2)], None),
        (["a"], [("i", i2), ("i", i2)], None),
    ]


def test_packed_rebuild_rejects_malformed_states():
    for names, columns, rn in packed_malformed_states():
        with pytest.raises(ValueError, match=MALFORMED):
            R(names, columns, rn)
        pytest.raises(ValueError, R, list(names), list(columns), rn)


def test_raw_column_is_null_free():
    f = R(["c"], [("C", bytes(range(256)))], None)
    assert state(f)[1] == [("C", bytes(range(256)))]
    assert roundtrip(f).to_dict()["c"].tolist() == list(range(256))
    with pytest.raises(ValueError, match=MALFORMED):
        R(["c"], [("C", (b"\x01\x02", b"\x01"))], None)
    with pytest.raises(ValueError, match=MALFORMED):
        R(["c"], [("C", [1, None])], None)


def test_zero_row_and_one_row_frames():
    kinds = [
        ("g", ()),
        ("i", ()),
        ("l", ()),
        ("L", ()),
        ("C", ()),
        ("Z", ()),
        ("b", ()),
        ("D", ()),
        ("M", ()),
        ("t", ("UTC", "n")),
        ("T", ("s",)),
    ]
    names = [f"c{k}" for k in range(len(kinds))]
    for rn in (None, [], b""):
        f = R(names, [(k, b"", *aux) for k, aux in kinds], rn)
        assert len(f) == 0
        g = roundtrip(f)
        assert len(g) == 0 and g.names == tuple(names)
        assert state(g) == state(f)
        assert all(len(v) == 0 for v in g.to_dict().values())
    one = [1.5, 1, 1, 1, 1, 1j, True, 1, 86400000, 1, 1]
    for rn in (None, ["r"], struct.pack("<i", 5)):
        f = R(
            names,
            [
                (k, pack(k, [v]), *aux)
                for (k, aux), v in zip(kinds, one, strict=True)
            ],
            rn,
        )
        assert len(f) == 1
        assert state(roundtrip(f)) == state(f)


# The randomized pass: a model of the packed format decides each state --------


DATE64_DAY_MS = 86400000


def model(names, columns, rn):
    """None when the packed numeric state is malformed, else the state the
    rebuilt frame pickles to."""
    nrow = None
    out = []
    for col in columns:
        kind, payload = col[0], col[1]
        validity = None
        if kind == "L" and isinstance(payload, tuple):
            if len(payload) != 2:
                return None
            payload, validity = payload
            if type(validity) is not bytes:
                return None
        if type(payload) is not bytes or len(payload) % ELT[kind]:
            return None
        n = len(payload) // ELT[kind]
        if nrow is None:
            nrow = n
        if n != nrow:
            return None
        if kind == "b" and any(
            v not in (0, 1, NA32) for v in struct.unpack(f"<{n}i", payload)
        ):
            return None
        if kind == "M" and any(
            v != NA64 and v % DATE64_DAY_MS != 0
            for v in struct.unpack(f"<{n}q", payload)
        ):
            return None
        if validity is not None:
            if len(validity) != (n + 7) // 8:
                return None
            if n & 7 and validity[-1] >> (n & 7):
                return None
            lanes = bytearray(payload)
            nulls = 0
            for k in range(n):
                if not (validity[k >> 3] >> (k & 7)) & 1:
                    lanes[8 * k : 8 * k + 8] = bytes(8)
                    nulls += 1
            payload = (bytes(lanes), validity) if nulls else payload
        out.append((kind, payload, *col[2:]))
    if rn is not None and (type(rn) is not bytes or len(rn) != 4 * nrow):
        return None
    return (names, out, rn)


def random_state(rng):
    n = rng.choice([0, 1, 2, 7, 8, 9, 16, 17, 33])
    ncols = rng.randint(1, 4)
    columns = []
    for _ in range(ncols):
        kind = rng.choice("giLlCZbDMtT")
        if kind == "b":
            lanes = struct.pack(
                f"<{n}i", *(rng.choice([0, 1, NA32]) for _ in range(n))
            )
        elif kind == "M":
            whole_day = rng.random() < 0.8
            values = []
            for _ in range(n):
                if whole_day:
                    value = rng.choice(
                        [
                            NA64,
                            rng.randint(-2_000_000_001, 2_000_000_001)
                            * DATE64_DAY_MS,
                        ]
                    )
                else:
                    value = rng.choice([1, -1, DATE64_DAY_MS + 1])
                values.append(value)
            lanes = struct.pack(f"<{n}q", *values)
        else:
            lanes = rng.randbytes(n * ELT[kind])
        payload = lanes
        if kind == "L" and rng.random() < 0.7:
            bm = bytearray(rng.randbytes((n + 7) // 8))
            if n & 7:
                bm[-1] &= (1 << (n & 7)) - 1
            if rng.random() < 0.2:
                bm = bytearray(b"\xff" * len(bm))
                if n & 7:
                    bm[-1] = (1 << (n & 7)) - 1
            payload = (lanes, bytes(bm))
        aux = {"t": ("UTC", rng.choice("smun")), "T": (rng.choice("smun"),)}
        columns.append((kind, payload, *aux.get(kind, ())))
    rn = rng.choice([None, None, rng.randbytes(4 * n)])
    return [f"c{k}" for k in range(ncols)], columns, rn


def damage(rng, names, columns, rn):
    """One random edit, which may or may not leave the state well formed."""
    k = rng.randrange(len(columns))
    kind, payload, *aux = columns[k]
    pair = isinstance(payload, tuple)
    part = rng.randrange(2) if pair else 0
    buf = bytearray(payload[part] if pair else payload)
    edit = rng.choice(["cut", "grow", "flip", "pad", "rn", "arity"])
    if edit == "cut" and buf:
        del buf[rng.randrange(len(buf)) :]
    elif edit == "grow":
        buf += rng.randbytes(rng.choice([1, 3, 4, 8, 16]))
    elif edit == "flip" and buf:
        buf[rng.randrange(len(buf))] ^= 1 << rng.randrange(8)
    elif edit == "pad" and pair and payload[1]:
        buf = bytearray(payload[1])
        buf[-1] |= 0x80
        part = 1
    elif edit == "rn":
        n = len(rn) // 4 if rn is not None else 1
        rn = rng.randbytes(rng.choice([0, 4 * n + 1, 4 * n + 4, 3]))
    elif edit == "arity" and pair:
        payload = rng.choice([payload[:1], (*payload, b"")])
        columns[k] = (kind, payload, *aux)
        return names, columns, rn
    if pair:
        payload = tuple(
            bytes(buf) if j == part else p for j, p in enumerate(payload)
        )
    else:
        payload = bytes(buf)
    columns[k] = (kind, payload, *aux)
    return names, columns, rn


def test_packed_rebuild_randomized():
    rng = random.Random(20261210)
    accepted = rejected = 0
    for _ in range(4000):
        names, columns, rn = random_state(rng)
        if rng.random() < 0.6:
            names, columns, rn = damage(rng, names, columns, rn)
        want = model(names, columns, rn)
        if want is None:
            rejected += 1
            with pytest.raises(ValueError, match=MALFORMED):
                R(names, columns, rn)
            continue
        accepted += 1
        f = R(names, columns, rn)
        assert state(f) == want
        assert state(roundtrip(f)) == want
    assert accepted > 1000 and rejected > 1000
