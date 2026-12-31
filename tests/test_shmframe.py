"""The MIZL frame writer (Phase 3.6) and the export-provenance REF
(Phase 3.8): in-process coverage over the foreign_pair harness (the host
stages for an R peer word) and same-language channels. The real-R
round-trips are test_crosslang.py's."""

import gc
import pickle
import subprocess
import sys
import textwrap

import pytest
from tests.helpers import CAPS_R, CAPS_R_REF, foreign_pair

import pymizu
from pymizu import _pymizu

pa = pytest.importorskip("pyarrow", reason="the frame writer is Arrow-fed")
np = pytest.importorskip("numpy")


def same_pair():
    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(h.token)
    p.ready_set()
    assert h.ready_wait(10)
    return h, p


def big_table(n=None, with_nulls=True):
    """A frame past the zero-copy floor by default, one column per kind."""
    import datetime

    if n is None:
        n = max(
            20000, 4 * _pymizu.MIZU_ZC_FLOOR // np.dtype(np.float64).itemsize
        )

    def maybe(vals, k):
        return None if with_nulls and k % 10 == 0 else vals

    return pa.table(
        {
            "i": pa.array([maybe(k, k) for k in range(n)], type=pa.int32()),
            "x": pa.array(
                [maybe(k * 0.5, k) for k in range(n)], type=pa.float64()
            ),
            "l": pa.array([maybe(k, k) for k in range(n)], type=pa.int64()),
            "b": pa.array([maybe(k % 2 == 0, k) for k in range(n)]),
            "s": pa.array([maybe(f"s{k % 100}", k) for k in range(n)]),
            "f": pa.array(
                [maybe(["u", "v", "w"][k % 3], k) for k in range(n)]
            ).dictionary_encode(),
            "d": pa.array(
                [
                    maybe(
                        datetime.date(2020, 1, 1) + datetime.timedelta(days=k),
                        k,
                    )
                    for k in range(n)
                ],
                type=pa.date32(),
            ),
            "t": pa.array(
                [
                    maybe(
                        datetime.datetime(2021, 1, 1)
                        + datetime.timedelta(seconds=k),
                        k,
                    )
                    for k in range(n)
                ],
                type=pa.timestamp("us"),
            ),
        }
    )


def test_mizl_frame_fixed_width():
    h, p = foreign_pair(caps=CAPS_R)
    tbl = big_table(with_nulls=False).select(["i", "x", "l", "b"])
    h.send(tbl)
    f = p.recv(10)
    assert type(f).__name__ == "Frame"
    d = f.to_dict()
    assert type(d["i"].base).__name__ == "_ShmView"  # region-backed
    assert not d["i"].flags.writeable
    assert d["i"].dtype == np.int32 and d["i"][1:4].tolist() == [1, 2, 3]
    assert d["x"].dtype == np.float64 and d["x"][1] == 0.5
    assert d["l"].dtype == np.int64 and d["l"][1] == 1
    # NA-free by the validity section: to_dict applies the copied-read rule
    assert d["b"].dtype == np.bool_
    assert d["b"][1:4].tolist() == [False, True, False]
    t = pa.table(f)
    assert t.schema.field("b").type == pa.bool_()  # LGL exports bool
    assert all(t.column(c).null_count == 0 for c in t.column_names)
    p.destroy()
    h.destroy()


def test_mizl_frame_recycles_region_with_garbage_header():
    h, p = foreign_pair(caps=CAPS_R)
    garbage = "x" * 400000
    values = np.arange(40000, dtype=np.float64)
    try:
        h.send(garbage)
        assert p.recv(5) == garbage
        h.send(pa.table({"x": values}))
        f = p.recv(10)
        d = f.to_dict()
        assert np.array_equal(d["x"], values)
        assert d["x"].base.flags == 0
    finally:
        p.destroy()
        h.destroy()


def test_mizl_foreign_frame_from_arrow_matches_table():
    n = 20000
    tbl = pa.table(
        {
            "x": pa.array(
                [None if k % 10 == 0 else k * 0.5 for k in range(n)]
            ),
            "s": pa.array(
                [None if k % 10 == 0 else f"s{k % 100}" for k in range(n)]
            ),
        }
    )
    h0, p0 = foreign_pair(caps=CAPS_R)
    h1, p1 = foreign_pair(caps=CAPS_R)
    h0.send(tbl)
    h1.send(pymizu.Frame.from_arrow(tbl))
    direct = p0.recv(10)
    framed = p1.recv(10)
    assert type(framed.to_dict()["x"].base).__name__ == "_ShmView"
    assert pa.table(framed).equals(pa.table(direct))
    assert _pymizu._write_stream(framed) == _pymizu._write_stream(direct)
    p1.destroy()
    h1.destroy()
    p0.destroy()
    h0.destroy()


def test_mizl_frame_nulls_and_validity():
    h, p = foreign_pair(caps=CAPS_R)
    h.send(big_table().select(["i", "x", "l", "b"]))
    f = p.recv(10)
    d = f.to_dict()
    # the raw page buffers keep the in-band sentinels
    assert d["i"][0] == -(2**31) and d["i"][1] == 1
    assert np.isnan(d["x"][0]) and d["x"][1] == 0.5
    assert d["l"][0] == -(2**63)
    # the Arrow exports read NA-honest off the validity sections
    t = pa.table(f)
    for c in ("i", "x", "l", "b"):
        assert t.column(c).null_count == 2000
    assert t.column("i").slice(0, 3).to_pylist() == [None, 1, 2]
    p.destroy()
    h.destroy()


def test_mizl_frame_repeated_exports():
    # repeat exports serve the recorded null counts (the STR64 check, the
    # borrowed bitmaps and the scan-built bitmaps all count once) and the
    # cached NUL name store: schema and values are exact every time
    h, p = foreign_pair(caps=CAPS_R)
    h.send(big_table().select(["i", "x", "l", "b", "s", "f", "d", "t"]))
    f = p.recv(10)
    names = ["i", "x", "l", "b", "s", "f", "d", "t"]
    for _ in range(3):
        t = pa.table(f)
        assert t.schema.names == names
        for c in names:
            assert t.column(c).null_count == 2000
        assert t.column("i").slice(0, 3).to_pylist() == [None, 1, 2]
        assert t.column("s").slice(0, 3).to_pylist() == [None, "s1", "s2"]
        assert t.column("f").slice(1, 1).to_pylist() == ["v"]
    p.destroy()
    h.destroy()


def test_mizl_frame_string_forms():
    h, p = foreign_pair(caps=CAPS_R)
    n = 20000
    base = [f"s{k % 100}" for k in range(n)]
    # utf8 (i32 offsets), large_utf8 (i64), and polars' string_view
    h.send(
        pa.table(
            {
                "u": pa.array(base, type=pa.string()),
                "U": pa.array(base, type=pa.large_string()),
            }
        )
    )
    f = p.recv(10)
    d = f.to_dict()
    assert d["u"][:3] == ["s0", "s1", "s2"]
    assert d["U"][:3] == ["s0", "s1", "s2"]
    pl = pytest.importorskip("polars")
    h.send(pl.DataFrame({"v": base}))
    f2 = p.recv(10)
    assert f2.to_dict()["v"][:3] == ["s0", "s1", "s2"]
    p.destroy()
    h.destroy()


def test_mizl_frame_string_nulls():
    h, p = foreign_pair(caps=CAPS_R)
    n = 20000
    vals = [None if k % 7 == 0 else f"s{k}" for k in range(n)]
    h.send(pa.table({"s": pa.array(vals)}))
    f = p.recv(10)
    d = f.to_dict()
    assert d["s"][0] is None and d["s"][1] == "s1"
    assert pa.table(f).column("s").null_count == len(
        [k for k in range(n) if k % 7 == 0]
    )
    p.destroy()
    h.destroy()


def test_strview_resent_to_a_no_mizs_peer_copies():
    # a string view re-sent to a peer short of MIZU_CAP_MIZS: the
    # by-value fallback — the list conversion, never the region name
    n = 20000
    vals = [f"s{k}" for k in range(n)]
    h0, p0 = foreign_pair(caps=CAPS_R)
    h0.send(vals)
    sv = p0.recv(10)
    assert type(sv).__name__ == "_ShmStrView"
    h, p = foreign_pair(caps=CAPS_R & ~_pymizu.MIZU_CAP_MIZS)
    assert h.send(sv) is None
    got = p.recv(10)
    assert type(got) is list and got == vals
    p.destroy()
    h.destroy()
    p0.destroy()
    h0.destroy()


def test_mizl_frame_dictionary_and_temporal():
    h, p = foreign_pair(caps=CAPS_R)
    h.send(big_table().select(["f", "d", "t"]))
    f = p.recv(10)
    d = f.to_dict()
    assert d["f"][1:4] == ["v", "w", "u"]
    assert d["f"][0] is None
    assert str(d["d"].dtype) == "datetime64[D]"
    assert str(d["d"][1]) == "2020-01-02"
    assert str(d["t"].dtype) == "datetime64[us]"
    t = pa.table(f)
    assert t.schema.field("f").type == pa.dictionary(pa.int32(), pa.string())
    assert t.column("f").null_count == 2000
    assert t.schema.field("d").type == pa.date32()
    assert t.schema.field("t").type == pa.timestamp("us", tz="UTC")
    p.destroy()
    h.destroy()


def test_mizl_frame_date64_multibatch_extremes():
    day = 86400000
    max_day = (2**63 - 1) // day
    values = [max_day * day, None, -max_day * day] + [
        k * day for k in range(3, 20000)
    ]
    chunks = [values[:10000], values[10000:]]
    table = pa.table(
        {
            "d": pa.chunked_array(
                [pa.array(c, type=pa.date64()) for c in chunks]
            )
        }
    )
    h, p = foreign_pair(caps=CAPS_R)
    try:
        assert h.send(table) is None
        f = p.recv(10)
        got = f.to_dict()["d"]
        assert got.dtype == np.dtype("datetime64[D]")
        assert got[:3].view(np.int64).tolist() == [
            max_day,
            -(2**63),
            -max_day,
        ]
        out = pa.table(f).column("d")
        assert out.type == pa.date64()
        assert out.cast(pa.int64()).to_pylist() == values
    finally:
        p.destroy()
        h.destroy()


def test_foreign_inline_frame_date64_extremes():
    day = 86400000
    max_day = (2**63 - 1) // day
    values = [max_day * day, None, -max_day * day, day]
    f = pymizu.Frame.from_arrow(
        pa.table({"d": pa.array(values, type=pa.date64())})
    )
    h, p = foreign_pair(caps=0)
    try:
        assert h.send(f) is None
        got = p.recv(10)
        assert got.to_dict()["d"].view(np.int64).tolist() == [
            max_day,
            -(2**63),
            -max_day,
            1,
        ]
        out = pa.table(got).column("d")
        assert out.type == pa.date64()
        assert out.cast(pa.int64()).to_pylist() == values
    finally:
        p.destroy()
        h.destroy()


def test_same_language_frame_date64_region():
    day = 86400000
    max_day = (2**63 - 1) // day
    values = [max_day * day, None, -max_day * day] + [day] * 19997
    f = pymizu.Frame.from_arrow(
        pa.table({"d": pa.array(values, type=pa.date64())})
    )
    h, p = same_pair()
    try:
        assert h.send(f) is None
        got = p.recv(10)
        assert _pymizu._frame_debug(got)["region"] is not None
        assert got.to_dict()["d"][:3].view(np.int64).tolist() == [
            max_day,
            -(2**63),
            -max_day,
        ]
        out = pa.table(got).column("d")
        assert out.type == pa.date64()
        assert out.cast(pa.int64()).to_pylist() == values
        assert h.send(f) is None
        again = p.recv(10)
        assert (
            pa.table(again).column("d").cast(pa.int64()).to_pylist() == values
        )
    finally:
        p.destroy()
        h.destroy()


def test_mizl_frame_multibatch_and_sliced():
    h, p = foreign_pair(caps=CAPS_R)
    n = 20000
    t = pa.table(
        {
            "a": pa.chunked_array(
                [
                    pa.array(
                        [None if k % 3 == 0 else k for k in range(n // 2)],
                        type=pa.int32(),
                    ),
                    pa.array([k for k in range(n // 2, n)], type=pa.int32()),
                ]
            ),
            "s": pa.chunked_array(
                [
                    pa.array([f"a{k}" for k in range(n // 2)]),
                    pa.array(
                        [
                            None if k % 2 == 0 else f"b{k}"
                            for k in range(n // 2)
                        ]
                    ),
                ]
            ),
        }
    )
    h.send(t)
    f = p.recv(10)
    d = f.to_dict()
    assert d["a"][0] == -(2**31) and d["a"][1] == 1 and d["a"][n - 1] == n - 1
    assert d["s"][0] == "a0" and d["s"][n // 2] is None
    assert pa.table(f).column("a").null_count == len(
        [k for k in range(n // 2) if k % 3 == 0]
    )
    # a sliced column (a nonzero Arrow offset)
    h.send(
        pa.table(
            {"i": pa.array([k for k in range(n)], type=pa.int32()).slice(100)}
        )
    )
    f2 = p.recv(10)
    d2 = f2.to_dict()
    assert len(f2) == n - 100 and d2["i"][:3].tolist() == [100, 101, 102]
    p.destroy()
    h.destroy()


def test_mizl_frame_unaligned_batches_and_null_runs():
    # shifted validity copies across batch boundaries and whole-word fills
    lengths = (131, 2, 64, 19803)
    offsets = (3, 6, 5, 11)
    types = {
        "i": pa.int32(),
        "l": pa.int64(),
        "x": pa.float64(),
        "b": pa.bool_(),
        "d": pa.date32(),
        "t": pa.timestamp("us"),
    }
    batches = []
    for off, n in zip(offsets, lengths, strict=True):
        cols = {}
        for name, typ in types.items():
            vals = [
                None if name != "i" or k % 7 in (0, 2) else k
                for k in range(off + n)
            ]
            cols[name] = pa.array(vals, type=typ).slice(off, n)
        batches.append(pa.record_batch(cols))
    expected = pa.Table.from_batches(batches)
    reader = pa.RecordBatchReader.from_batches(expected.schema, batches)
    h, p = foreign_pair(caps=CAPS_R)
    try:
        assert h.send(reader) is None
        f = p.recv(10)
        out = pa.table(f)
        for name in expected.column_names:
            assert (
                out.column(name).to_pylist()
                == expected.column(name).to_pylist()
            )
        d = f.to_dict()
        assert np.isnan(d["x"]).all()
        assert (d["l"] == -(2**63)).all()
        assert (d["b"] == -(2**31)).all()
        assert np.isnat(d["d"]).all() and np.isnat(d["t"]).all()
    finally:
        p.destroy()
        h.destroy()


def test_mizl_frame_row_names_and_int64():
    h, p = foreign_pair(caps=CAPS_R)
    h.send(big_table(n=20000, with_nulls=False).select(["l"]))
    f = p.recv(10)
    assert f.row_names is None
    assert f.names == ("l",)
    p.destroy()
    h.destroy()


def test_mizl_declines():
    h, p = foreign_pair(caps=CAPS_R)
    n = 20000
    with pytest.raises(
        pymizu.DeclinedError, match="no portable home"
    ) as exc_info:
        h.send(
            pa.table(
                {
                    "s": pa.array(
                        [[k] for k in range(n)], type=pa.list_(pa.int32())
                    )
                }
            )
        )
    assert exc_info.value.path == "x"
    assert "no portable home" in exc_info.value.reason
    with pytest.raises(pymizu.DeclinedError, match="zero-column"):
        h.send(pa.table({}))
    pl = pytest.importorskip("polars")
    with pytest.raises(
        pymizu.DeclinedError, match="ordered factor capability"
    ):
        h.send(
            pl.DataFrame(
                {"e": pl.Series(["a"] * n, dtype=pl.Enum(["a", "b"]))}
            )
        )
    # uint8 with Arrow nulls: declined, never a sentinel write into the
    # 1-byte column — small (inline) and past the floor alike
    with pytest.raises(pymizu.DeclinedError, match="uint8"):
        h.send(pa.table({"u": pa.array([1, None, 3], type=pa.uint8())}))
    with pytest.raises(pymizu.DeclinedError, match="uint8"):
        h.send(
            pa.table(
                {
                    "u": pa.array(
                        [None if k % 5 == 0 else k % 256 for k in range(n)],
                        type=pa.uint8(),
                    )
                }
            )
        )
    p.destroy()
    h.destroy()


def test_mizl_capability_gate():
    # a peer short of the frame conjunction gets the attr copy instead:
    # caps 0, and ATTRS|MIZL without MIZS against a string column
    tbl = big_table().select(["i", "s"])
    for caps in (0, _pymizu.MIZU_CAP_ATTRS | _pymizu.MIZU_CAP_MIZL):
        h, p = foreign_pair(caps=caps)
        h.send(tbl)
        f = p.recv(10)
        d = f.to_dict()
        assert type(d["i"].base).__name__ != "_ShmView"  # a copy
        assert d["i"][1:4].tolist() == [1, 2, 3]
        assert d["s"][0] is None and d["s"][1] == "s1"
        p.destroy()
        h.destroy()


def test_same_language_frame_mizl():
    # a pymizu.Frame past the floor crosses Python -> Python as MIZL: a
    # region-backed Frame reads back (container-exact)
    h0, p0 = foreign_pair()  # a copy-backed Frame, built off the corpus path
    h0.send(big_table().select(["i", "x", "s", "f", "t"]))
    f = p0.recv(10)
    h, p = same_pair()
    h.send(f)
    got = p.recv(10)
    assert type(got).__name__ == "Frame"
    d = got.to_dict()
    assert type(d["i"].base).__name__ == "_ShmView"
    assert d["i"][0] == -(2**31) and d["i"][1] == 1
    assert d["x"][1] == 0.5
    assert d["s"][0] is None and d["s"][1] == "s1"
    assert d["f"][1] == "v"
    assert pa.table(got).column("i").null_count == 2000
    # the tzone rides the leaf blob verbatim
    assert pa.table(got).schema.field("t").type == pa.timestamp("us", tz="UTC")
    p.destroy()
    h.destroy()
    p0.destroy()
    h0.destroy()


def test_same_language_frame_row_names_blob():
    # a custom row_names rides the region's root blob (blob_frame): the
    # str list and the int32 array forms both read back verbatim
    n = 20000
    f = _pymizu._frame_rebuild(
        ["i", "s"],
        [("i", list(range(n))), ("s", [f"s{k % 100}" for k in range(n)])],
        [f"r{k}" for k in range(n)],
    )
    g = _pymizu._frame_rebuild(
        ["i"], [("i", list(range(n)))], list(range(100, 100 + n))
    )
    h, p = same_pair()
    h.send(f)
    h.send(g)
    got, got2 = p.recv(10), p.recv(10)
    assert got.row_names[:3] == ["r0", "r1", "r2"]
    assert got.to_dict()["i"][n - 1] == n - 1
    assert list(got2.row_names[:3]) == [100, 101, 102]
    p.destroy()
    h.destroy()


def test_foreign_frame_complex_stays_by_value():
    n = 4096
    f = _pymizu._frame_rebuild(
        ["z", "i"],
        [("Z", [complex(k, -k) for k in range(n)]), ("i", list(range(n)))],
        None,
    )
    h, p = foreign_pair(caps=CAPS_R)
    h.send(f)
    got = p.recv(10)
    d = got.to_dict()
    assert type(d["z"].base).__name__ != "_ShmView"
    assert d["z"][:3].tolist() == [0j, 1 - 1j, 2 - 2j]
    assert d["i"][:3].tolist() == [0, 1, 2]
    p.destroy()
    h.destroy()


def test_foreign_frame_row_names_region():
    n = 20000
    f = _pymizu._frame_rebuild(
        ["i", "s"],
        [("i", list(range(n))), ("s", [f"s{k % 100}" for k in range(n)])],
        [f"r{k}" for k in range(n)],
    )
    h, p = foreign_pair(caps=CAPS_R)
    h.send(f)
    got = p.recv(10)
    assert got.row_names[:3] == ["r0", "r1", "r2"]
    assert type(got.to_dict()["i"].base).__name__ == "_ShmView"
    p.destroy()
    h.destroy()


@pytest.mark.parametrize(
    ("rows", "arena_size"),
    [(2, 1 << 16), (400, 1 << 16), (400, 1024)],
    ids=["inline", "arena", "shm-raw"],
)
def test_foreign_frame_custom_root_copy_tiers(rows, arena_size):
    names = ["i", "s"]
    columns = [
        ("i", list(range(rows))),
        ("s", [f"s{k}" for k in range(rows)]),
    ]
    row_names = [f"r{k}" for k in range(rows)]
    f = _pymizu._frame_rebuild(names, columns, row_names)
    stream = _pymizu._write_stream(f)
    plain_class = b"\x04" + (10).to_bytes(4, "little") + b"data.frame"
    extended_class = (
        b"\x0b"
        + (3).to_bytes(8, "little")
        + (6).to_bytes(4, "little")
        + b"tbl_df"
        + (3).to_bytes(4, "little")
        + b"tbl"
        + (10).to_bytes(4, "little")
        + b"data.frame"
    )
    stream = stream.replace(plain_class, extended_class, 1)
    root_dict = b"\x0d" + (3).to_bytes(8, "little")
    assert stream.count(root_dict) == 1
    stream = stream.replace(root_dict, b"\x0d" + (4).to_bytes(8, "little"), 1)
    note = b"\x04" + (5).to_bytes(4, "little") + b"hello"
    stream += (4).to_bytes(4, "little") + b"note" + note
    f = _pymizu._read_stream(stream)
    assert f._r_attrs == (("tbl_df", "tbl", "data.frame"), [("note", note)])
    h = _pymizu._channel_new(64, 1024, arena_size, False, b"")
    caps = CAPS_R | _pymizu.MIZU_CAP_LABELED
    p, _ = _pymizu._channel_attach(h.token, _ident=(_pymizu.MIZU_LANG_R, caps))
    p.ready_set()
    assert h.ready_wait(10)
    try:
        assert h.send(f) is None
        got = p.recv(10)
        assert got.names == ("i", "s")
        assert got.row_names == row_names
        assert got._r_attrs == f._r_attrs
        d = got.to_dict()
        assert d["i"].tolist() == list(range(rows))
        assert d["s"] == [f"s{k}" for k in range(rows)]
        assert type(d["i"].base).__name__ != "_ShmView"
    finally:
        p.destroy()
        h.destroy()


def test_same_language_frame_one_row_region_blob():
    # a one-row frame can still reach the region (a big string column):
    # the blob's scalar row-names form
    big = "x" * 40000
    f = _pymizu._frame_rebuild(["s"], [("s", [big])], ["only"])
    h, p = same_pair()
    h.send(f)
    got = p.recv(10)
    assert got.row_names == ["only"]
    assert got.to_dict()["s"][0] == big
    p.destroy()
    h.destroy()


def test_same_language_small_frame_pickles():
    h0, p0 = foreign_pair()
    h0.send(pa.table({"i": pa.array([1, 2, 3], type=pa.int32())}))
    f = p0.recv(10)
    h, p = same_pair()
    h.send(f)
    got = p.recv(10)
    d = got.to_dict()
    assert type(d["i"].base).__name__ != "_ShmView"  # a pickle copy
    assert d["i"].tolist() == [1, 2, 3]
    p.destroy()
    h.destroy()
    p0.destroy()
    h0.destroy()


def test_same_language_stage_cache_resend():
    # the stage construction caches at the first send: repeated sends of
    # one Frame — heap-backed or region-backed — ride it, wire-exact
    h0, p0 = foreign_pair()
    h0.send(big_table(with_nulls=False).select(["i", "x", "l", "b"]))
    f = p0.recv(10)
    h, p = same_pair()
    assert _pymizu._frame_debug(f)["stage_cached"] is False
    h.send(f)
    assert _pymizu._frame_debug(f)["stage_cached"] is True
    g = p.recv(10)
    h.send(f)  # the cache's second serve
    g2 = p.recv(10)
    for k in ("i", "x", "l", "b"):
        assert g2.to_dict()[k].tolist() == g.to_dict()[k].tolist()
    # a region-backed frame re-sent: the same cache over its own mapping
    # (the borrowed columns read in place)
    p.send(g)
    r = h.recv(10)
    p.send(g)
    r2 = h.recv(10)
    for k in ("i", "x", "l", "b"):
        assert r2.to_dict()[k].tolist() == r.to_dict()[k].tolist()
    p.destroy()
    h.destroy()
    p0.destroy()
    h0.destroy()


def test_same_language_pandas_stays_pandas():
    pd = pytest.importorskip("pandas")
    n = 20000
    df = pd.DataFrame(
        {
            "i": np.arange(n, dtype=np.int32),
            "x": np.arange(n, dtype=np.float64),
        }
    )
    h, p = same_pair()
    h.send(df)
    got = p.recv(10)
    assert isinstance(got, pd.DataFrame)  # pickle, container-exact
    assert got["i"].iloc[1] == 1
    p.destroy()
    h.destroy()


def test_pool_frame_result_mizl():
    # a homogeneous pool: a Frame result stages MIZL and the submitter
    # reads a region-backed Frame
    from tests.helpers import frame_unpickle

    pool = pymizu.Pool.create(2)
    h0, p0 = foreign_pair()
    h0.send(big_table().select(["i", "x"]))
    f = p0.recv(10)
    try:
        task = pool.submit(frame_unpickle, pickle.dumps(f))
        got = task.collect(30)
        assert type(got).__name__ == "Frame"
        d = got.to_dict()
        assert type(d["i"].base).__name__ == "_ShmView"
        assert d["i"][0] == -(2**31) and d["i"][1] == 1
    finally:
        pool.destroy()
        p0.destroy()
        h0.destroy()


# the export-provenance REF


def provenance_setup():
    """host h1 (R peer word) stages a fixed-width frame; the test process
    imports the received region-backed Frame into polars and sends the
    polars frame on a second foreign channel."""
    pl = pytest.importorskip("polars")
    h1, p1 = foreign_pair(caps=CAPS_R)
    h1.send(big_table(with_nulls=False).select(["i", "x", "l"]))
    f = p1.recv(10)
    df = pl.DataFrame(f)
    h2, p2 = foreign_pair(caps=CAPS_R)
    return h1, p1, f, df, h2, p2


def test_provenance_ref_unmodified():
    # an unmodified round trip stages REF: the region's refcount gains the
    # relayed read's add, REFHELD is set, and no new region is written
    h1, p1, f, df, h2, p2 = provenance_setup()
    rc0 = f.to_dict()["i"].base.refcount
    flags0 = f.to_dict()["i"].base.flags
    h2.send(df)
    got = p2.recv(10)
    assert type(got).__name__ == "Frame"
    d = got.to_dict()
    assert d["i"][1:4].tolist() == [1, 2, 3]
    assert d["x"][1] == 0.5
    assert f.to_dict()["i"].base.refcount == rc0 + 1  # the REF's add
    assert (
        f.to_dict()["i"].base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    )  # REFHELD
    assert flags0 & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_ref_pyarrow_strings():
    # pyarrow hands back every exported buffer, string and factor columns
    # included, so its unmodified round trips REF too
    h1, p1 = foreign_pair(caps=CAPS_R)
    h1.send(big_table(with_nulls=False).select(["i", "s", "f"]))
    f = p1.recv(10)
    t = pa.table(f)
    rc0 = f.to_dict()["i"].base.refcount  # the export pins a loan
    h2, p2 = foreign_pair(caps=CAPS_R)
    h2.send(t)
    got = p2.recv(10)
    d = got.to_dict()
    assert d["s"][:2] == ["s0", "s1"]
    assert d["f"][1] == "v"
    assert f.to_dict()["i"].base.refcount == rc0 + 1
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_modifications_copy():
    # every modification fails the record and takes the layout write: the
    # modified values arrive, the original region's refcount unmoved
    pl = pytest.importorskip("polars")
    n = 20000
    h1, p1, f, df, h2, p2 = provenance_setup()
    rc0 = f.to_dict()["i"].base.refcount
    cases = [
        # new nulls over the same values
        (
            df.with_columns(
                pl.when(pl.col("i") < 5)
                .then(None)
                .otherwise(pl.col("i"))
                .name.keep()
            ),
            lambda d: d["i"][0] == -(2**31) and d["i"][5] == 5,
        ),
        (df.rename({"i": "j"}), lambda d: d["j"][1] == 1),
        (df.head(n - 1), lambda d: d["i"][1] == 1),
        (
            df.with_columns((pl.col("i") * 2).alias("j")),
            lambda d: d["j"][1] == 2,
        ),
        # a Date cast (a new type over the same bytes): a Date leaf, no REF
        (
            df.with_columns(pl.col("i").cast(pl.Date)),
            lambda d: str(d["i"].dtype) == "datetime64[D]",
        ),
    ]
    for mod, check in cases:
        h2.send(mod)
        got = p2.recv(10)
        d = got.to_dict()
        assert len(got) == len(mod) and check(d)
        assert f.to_dict()["i"].base.refcount == rc0  # never the REF
        # CAPS_R has no MIZL_REF: a partial match writes every column —
        # no remote leaves, no REFHELD (the conditional conjunction)
        assert f.to_dict()["i"].base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


# the per-column REF (MIZL directory tag 33)


def test_provenance_remote_leaf_one_computed():
    # the payoff row: one computed column — the unmodified two cross as
    # remote leaves over the source region, the computed one a layout
    # leaf; pymizu's own frame path reads them back (tree_column)
    pl = pytest.importorskip("polars")
    h1, p1 = foreign_pair(caps=CAPS_R_REF)
    h1.send(big_table(with_nulls=False).select(["i", "x", "l"]))
    f = p1.recv(10)
    df = pl.DataFrame(f).with_columns((pl.col("x") * 2).alias("x"))
    src = f.to_dict()["i"].base  # a view over the source region
    rc0 = src.refcount
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    h2.send(df)
    got = p2.recv(10)
    # one deduped hold's counted loan for both remote columns (one open,
    # one loan per distinct referenced region), and REFHELD
    assert src.refcount == rc0 + 1
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    d = got.to_dict()
    # the remote columns: views whose refcount word is the source
    # region's own (the aliasing proof), values exact
    assert d["i"].base.refcount == src.refcount
    assert d["l"].base.refcount == src.refcount
    assert d["i"][1:4].tolist() == [1, 2, 3]
    assert d["l"][1] == 1
    # the computed column: the new values, laid out in the frame's region
    assert d["x"][1:4].tolist() == [1.0, 2.0, 3.0]
    del d, got
    gc.collect()
    assert src.refcount == rc0  # the hold and view loans released
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_remote_leaf_deduped_hold():
    # K matched columns over ONE referenced region: the read takes one
    # open and one counted loan however wide the match — the region's
    # refcount word is the proof (mirroring mizu's rc_of)
    pl = pytest.importorskip("polars")
    h1, p1 = foreign_pair(caps=CAPS_R_REF)
    h1.send(big_table(with_nulls=False).select(["i", "x", "l", "s"]))
    f = p1.recv(10)
    df = pl.DataFrame(f).with_columns((pl.col("x") * 2).alias("x"))
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    h2.send(df)
    got = p2.recv(10)
    # i, l and s all remote over the one region: a single hold
    assert src.refcount == rc0 + 1
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    d = got.to_dict()
    assert d["i"].base.refcount == src.refcount
    assert d["l"].base.refcount == src.refcount
    assert d["i"][1:4].tolist() == [1, 2, 3]
    assert d["l"][1] == 1
    assert d["s"][:3] == ["s0", "s1", "s2"]
    assert d["x"][1:4].tolist() == [1.0, 2.0, 3.0]
    del d, got
    gc.collect()
    assert src.refcount == rc0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_remote_leaf_two_exports():
    # columns matched from two acquisitions: one remote leaf each (no
    # whole-frame candidate), both regions' refcounts bump
    pl = pytest.importorskip("polars")
    h1, p1 = foreign_pair(caps=CAPS_R_REF)
    h1.send(big_table(with_nulls=False).select(["i", "x", "l"]))
    f1 = p1.recv(10)
    h1b, p1b = foreign_pair(caps=CAPS_R_REF)
    h1b.send(big_table(with_nulls=False).select(["i", "x", "l"]))
    f2 = p1b.recv(10)
    df1, df2 = pl.DataFrame(f1), pl.DataFrame(f2)
    mod = df1.with_columns(df2["l"])  # [f1.i, f1.x, f2.l]
    src1 = f1.to_dict()["i"].base
    src2 = f2.to_dict()["i"].base
    rc1, rc2 = src1.refcount, src2.refcount
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    h2.send(mod)
    got = p2.recv(10)
    assert src1.refcount == rc1 + 1  # columns i, x: one deduped hold
    assert src2.refcount == rc2 + 1  # column l
    assert (
        src1.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
        and src2.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    )
    d = got.to_dict()
    assert d["i"].base.refcount == src1.refcount
    assert d["l"].base.refcount == src2.refcount
    assert d["i"][1:4].tolist() == [1, 2, 3]
    assert d["x"][1] == 0.5 and d["l"][1] == 1
    del d, got
    gc.collect()
    assert src1.refcount == rc1 and src2.refcount == rc2
    h2.destroy()
    p2.destroy()
    p1b.destroy()
    h1b.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_validation_failure_releases_export():
    n = 20000
    h1, p1 = foreign_pair(caps=CAPS_R_REF)
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    try:
        h1.send(big_table(with_nulls=False).select(["i", "x"]))
        f = p1.recv(10)
        src = f.to_dict()["i"].base
        rc0 = src.refcount
        exported = pa.table(f)
        assert src.refcount == rc0 + 1
        outgoing = exported.append_column(
            "u",
            pa.array(
                [None if k % 5 == 0 else k % 256 for k in range(n)],
                type=pa.uint8(),
            ),
        )
        with pytest.raises(pymizu.DeclinedError, match="uint8"):
            h2.send(outgoing)
        del outgoing, exported
        gc.collect()
        # A leaked provenance hit would defer the export's loan release.
        assert src.refcount == rc0
    finally:
        p2.destroy()
        h2.destroy()
        p1.destroy()
        h1.destroy()


def test_provenance_remote_leaf_all_remote_with_nulls():
    # every column a remote leaf, matched from two acquisitions, with
    # null-carrying referenced columns: the header tallies no remote
    # nulls (the vcount exclusion — a tallied one would check corrupt,
    # failing the receive), the table rows carry the claims, and the
    # receive is exact, nulls included
    pl = pytest.importorskip("polars")
    h1, p1 = foreign_pair(caps=CAPS_R_REF)
    h1.send(big_table().select(["i", "x", "l"]))  # nulls every 10th
    f1 = p1.recv(10)
    h1b, p1b = foreign_pair(caps=CAPS_R_REF)
    h1b.send(big_table().select(["i", "x", "l"]))
    f2 = p1b.recv(10)
    df1, df2 = pl.DataFrame(f1), pl.DataFrame(f2)
    mod = df1.with_columns(df2["x"])  # [f1.i, f2.x, f1.l]
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    h2.send(mod)
    got = p2.recv(10)
    d = got.to_dict()
    assert d["i"][0] == -(2**31) and d["i"][1] == 1
    assert np.isnan(d["x"][0]) and d["x"][1] == 0.5
    assert d["l"][0] == -(2**63) and d["l"][1] == 1
    h2.destroy()
    p2.destroy()
    p1b.destroy()
    h1b.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_remote_leaf_dictionary():
    # an unmodified dictionary column REFs whole — codes and levels ride
    # the referenced leaf; a recomputed one falls to the layout write.
    # pyarrow mutates: it hands the untouched column's buffers back
    h1, p1 = foreign_pair(caps=CAPS_R_REF)
    h1.send(big_table(with_nulls=False).select(["i", "f"]))
    f = p1.recv(10)
    t = pa.table(f)
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    n = t.num_rows
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    mod = t.set_column(
        0, "i", pa.array([k * 2 for k in range(n)], type=pa.int32())
    )
    h2.send(mod)
    got = p2.recv(10)
    assert src.refcount == rc0 + 1  # only f is remote
    d = got.to_dict()
    assert d["f"][:3] == ["u", "v", "w"]  # the referenced factor leaf
    assert d["i"][1:4].tolist() == [2, 4, 6]
    # a recomputed dictionary: the layout write, no second remote leaf
    del d, got
    gc.collect()
    rc1 = src.refcount
    mod2 = t.set_column(1, "f", pa.array([f"s{k}" for k in range(n)]))
    h2.send(mod2)
    got = p2.recv(10)
    assert src.refcount == rc1 + 1  # i remote, f laid out
    d = got.to_dict()
    assert d["f"][:3] == ["s0", "s1", "s2"]
    assert d["i"][1:4].tolist() == [1, 2, 3]
    del d, got
    gc.collect()
    assert src.refcount == rc1
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_remote_leaf_dictionary_releveled_copies():
    # the same codes under a re-leveled dictionary: the sub-record
    # mismatch falls to the layout write; the values cross unchanged
    h1, p1 = foreign_pair(caps=CAPS_R_REF)
    h1.send(big_table(with_nulls=False).select(["i", "f"]))
    f = p1.recv(10)
    t = pa.table(f)
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    col = t.column("f").chunk(0)
    levels = pa.array(col.dictionary.to_pylist() + ["unused"])
    mod = t.set_column(
        1, "f", pa.DictionaryArray.from_arrays(col.indices, levels)
    )
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    h2.send(mod)
    got = p2.recv(10)
    assert src.refcount == rc0 + 1  # i remote, f laid out
    d = got.to_dict()
    assert d["f"][:3] == ["u", "v", "w"]
    assert d["i"][1:4].tolist() == [1, 2, 3]
    del d, got
    gc.collect()
    assert src.refcount == rc0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


# the polars string-column REF verification


def str_vals(n=20003, with_nulls=False):
    """A string column straddling the 12/13 string_view inline boundary:
    long, exactly 13, short, and exactly 12 bytes in rotation."""
    assert n % 8

    def val(k):
        if with_nulls and k % 7 == 0:
            return None  # nulls land on every length kind
        if k % 4 == 0:
            return f"long-string-value-{k}" * 2
        if k % 4 == 1:
            return f"{k:013d}"  # 13 bytes: a pointer view
        if k % 4 == 2:
            return f"{k:012d}"  # 12 bytes: the last inline length
        return f"s{k}"

    return [val(k) for k in range(n)]


def str_provenance_setup(with_nulls=False, caps=CAPS_R):
    """provenance_setup with the string column of str_vals."""
    pl = pytest.importorskip("polars")
    vals = str_vals(with_nulls=with_nulls)
    h1, p1 = foreign_pair(caps=caps)
    h1.send(
        pa.table(
            {
                "i": pa.array(range(len(vals)), type=pa.int32()),
                "s": pa.array(vals),
            }
        )
    )
    f = p1.recv(10)
    df = pl.DataFrame(f)
    h2, p2 = foreign_pair(caps=caps)
    return h1, p1, f, df, h2, p2, vals


def test_provenance_polars_string_column_refs():
    # polars re-views the exported strings (string_view): verified
    # read-only against the export record, the unmodified round trip
    # stages the whole-frame REF
    h1, p1, f, df, h2, p2, vals = str_provenance_setup()
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
    h2.send(df)
    got = p2.recv(10)
    d = got.to_dict()
    assert d["s"] == vals
    assert src.refcount == rc0 + 1
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_polars_string_column_refs_with_nulls():
    # the bitmap-equivalence path: the null-row skip is exercised on the
    # pointer half as well as the inline half (n not a multiple of 8, so
    # the bitmaps' tail byte is masked)
    h1, p1, f, df, h2, p2, vals = str_provenance_setup(with_nulls=True)
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    h2.send(df)
    got = p2.recv(10)
    d = got.to_dict()
    assert d["s"] == vals
    assert d["s"][0] is None and d["s"][7] is None  # long and short
    assert pa.table(got).column("s").null_count == len(
        [v for v in vals if v is None]
    )
    assert src.refcount == rc0 + 1
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_polars_string_modifications_copy():
    # every modification fails the verification and takes the layout
    # write: the modified values arrive, the original region unmoved
    pl = pytest.importorskip("polars")
    h1, p1, f, df, h2, p2, vals = str_provenance_setup()
    n = len(vals)
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    cases = [
        # a reorder: the re-viewed rows no longer address their own spans
        (df.sort("s"), lambda d: d["s"] == sorted(vals)),
        (
            df.filter(pl.col("i") % 2 == 0),
            lambda d: d["s"] == [v for k, v in enumerate(vals) if k % 2 == 0],
        ),
        # a slice (a nonzero Arrow offset)
        (df.slice(5, n - 10), lambda d: d["s"] == vals[5 : n - 5]),
        (
            df.with_columns(pl.col("s").str.to_uppercase()),
            lambda d: d["s"] == [v.upper() for v in vals],
        ),
        (
            df.with_columns(
                pl.when(pl.col("i") < 5)
                .then(None)
                .otherwise(pl.col("s"))
                .name.keep()
            ),
            lambda d: d["s"]
            == [None if k < 5 else v for k, v in enumerate(vals)],
        ),
    ]
    for mod, check in cases:
        h2.send(mod)
        got = p2.recv(10)
        d = got.to_dict()
        assert len(got) == len(mod) and check(d)
        assert src.refcount == rc0
        assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_polars_string_null_growth_copies():
    # the recorded column has nulls; more on top fail the null-set
    # equivalence by exact count: the layout write, the values intact
    pl = pytest.importorskip("polars")
    h1, p1, f, df, h2, p2, vals = str_provenance_setup(with_nulls=True)
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    mod = df.with_columns(
        pl.when(pl.col("i") % 7 == 1)
        .then(None)
        .otherwise(pl.col("s"))
        .name.keep()
    )
    h2.send(mod)
    got = p2.recv(10)
    d = got.to_dict()
    want = [None if k % 7 in (0, 1) else v for k, v in enumerate(vals)]
    assert d["s"] == want
    assert src.refcount == rc0
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_polars_string_recomputed_equal_copies():
    # a value-preserving recompute of long strings arrives with a fresh
    # data buffer: the provenance gate fails, the column copies. (An
    # all-short column recomputed to equal values passes instead — the
    # inline views carry no provenance, and the REF is sound: the values
    # are identical.)
    pl = pytest.importorskip("polars")
    n = 20003
    vals = [f"long-string-value-{k}" * 2 for k in range(n)]
    h1, p1 = foreign_pair(caps=CAPS_R)
    h1.send(
        pa.table(
            {"i": pa.array(range(n), type=pa.int32()), "s": pa.array(vals)}
        )
    )
    f = p1.recv(10)
    df = pl.DataFrame(f).with_columns(pl.col("s").str.to_lowercase())
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    h2, p2 = foreign_pair(caps=CAPS_R)
    h2.send(df)
    got = p2.recv(10)
    assert got.to_dict()["s"] == vals  # equal values, by copy
    assert src.refcount == rc0
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_polars_string_remote_leaf():
    # the verifier feeds the per-column path too: the unmodified string
    # column crosses as a remote leaf (tag 33), the computed one a layout
    # leaf
    pl = pytest.importorskip("polars")
    h1, p1, f, df, h2, p2, vals = str_provenance_setup(caps=CAPS_R_REF)
    df = df.with_columns((pl.col("i") * 2).alias("i"))
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    h2.send(df)
    got = p2.recv(10)
    # only the string column is remote: one counted loan, REFHELD set
    assert src.refcount == rc0 + 1
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    d = got.to_dict()
    assert d["s"] == vals  # off R's own region
    assert d["i"][1:4].tolist() == [2, 4, 6]
    del d, got
    gc.collect()
    assert src.refcount == rc0  # the remote leaf's loan released
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_received_vectors_as_frame_columns():
    n = 20000
    words = [f"long-string-value-{k}" for k in range(n)]
    h1, p1 = foreign_pair(caps=CAPS_R_REF)
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    try:
        h1.send(words)
        s = p1.recv(10)
        h1.send(np.arange(n, dtype=np.float64))
        v = p1.recv(10)
        h2.send(
            pa.table(
                {
                    "s": pa.array(s),
                    "v": pa.array(v.base),
                    "i": pa.array(range(n), type=pa.int32()),
                }
            )
        )
        d = p2.recv(10).to_dict()
        assert d["s"] == words
        assert d["v"].tolist() == list(range(n))
        assert d["i"].tolist() == list(range(n))
    finally:
        p2.destroy()
        h2.destroy()
        p1.destroy()
        h1.destroy()


def test_frame_column_index_range():
    f = pymizu.Frame.from_arrow(pa.table({"a": [1, 2], "b": ["x", "y"]}))
    assert f._column(1) == ["x", "y"]
    for i in (-1, 2, 2**70):
        with pytest.raises(IndexError):
            f._column(i)


def test_provenance_pyarrow_string_view_fresh_copies():
    # a string_view column built fresh (no polars): equal values, but the
    # data buffer is not the recorded span — the pointer-identity half
    # fails and the column copies
    n = 20003
    vals = [f"long-string-value-{k}" * 2 for k in range(n)]
    h1, p1 = foreign_pair(caps=CAPS_R)
    h1.send(
        pa.table(
            {"i": pa.array(range(n), type=pa.int32()), "s": pa.array(vals)}
        )
    )
    f = p1.recv(10)
    t = pa.table(f).set_column(1, "s", pa.array(vals, type=pa.string_view()))
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    h2, p2 = foreign_pair(caps=CAPS_R)
    h2.send(t)
    got = p2.recv(10)
    assert got.to_dict()["s"] == vals
    assert src.refcount == rc0
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_polars_string_reverse_copies():
    # a reversal over equal-length long strings: every re-viewed row is
    # length-exact but addresses another row's span — the pointer check
    # fails and the column copies with the values exact
    pl = pytest.importorskip("polars")
    n = 20003
    vals = [f"{k:013d}ab" for k in range(n)]  # all 15 bytes: pointer views
    h1, p1 = foreign_pair(caps=CAPS_R)
    h1.send(
        pa.table(
            {"i": pa.array(range(n), type=pa.int32()), "s": pa.array(vals)}
        )
    )
    f = p1.recv(10)
    df = pl.DataFrame(f).reverse()
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    h2, p2 = foreign_pair(caps=CAPS_R)
    h2.send(df)
    got = p2.recv(10)
    assert got.to_dict()["s"] == vals[::-1]
    assert src.refcount == rc0
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_polars_tiny_string_column_new_nulls_copies():
    # a short column (n < 8: the bitmap check is the tail-byte arm): new
    # nulls over the same values fail the null-free record's all-ones
    # read and the column copies
    pl = pytest.importorskip("polars")
    vals = ["x" * 40000] * 5  # long strings: the frame reaches the region
    h1, p1 = foreign_pair(caps=CAPS_R)
    h1.send(
        pa.table(
            {"i": pa.array(range(5), type=pa.int32()), "s": pa.array(vals)}
        )
    )
    f = p1.recv(10)
    df = pl.DataFrame(f).with_columns(
        pl.when(pl.col("i") < 2).then(None).otherwise(pl.col("s")).name.keep()
    )
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    h2, p2 = foreign_pair(caps=CAPS_R)
    h2.send(df)
    got = p2.recv(10)
    assert got.to_dict()["s"] == [None, None] + vals[2:]
    assert src.refcount == rc0
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_provenance_registry_cap_copies():
    # the registry caps at PYMIZU_PV_MAX live records: an export whose
    # record drops still sends — the round trip takes the layout write,
    # never a wrong REF. A subprocess pins the table's starting count.
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(REGISTRY_CAP_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr


REGISTRY_CAP_SCRIPT = """
try:
    import resource
except ImportError:  # Windows: no fd table to guard
    resource = None

import pyarrow as pa

from pymizu import _pymizu

if resource is not None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(hard, 8192), hard))
    except (OSError, ValueError):
        pass


def foreign_pair(
    caps=_pymizu.MIZU_CAP_MIZS
    | _pymizu.MIZU_CAP_ATTRS
    | _pymizu.MIZU_CAP_MIZL,
):
    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(
    h.token, _ident=(_pymizu.MIZU_LANG_R, caps)
)
    p.ready_set()
    assert h.ready_wait(10)
    return h, p


def big_frame():
    string_bytes = max(40000, _pymizu.MIZU_ZC_FLOOR + 1)
    return pa.table(
        {
            "i": pa.array(range(4), type=pa.int32()),
            "s": pa.array(["x" * string_bytes] * 4),
        }
    )


def roundtrip(t):
    h, p = foreign_pair()
    h.send(t)
    got = p.recv(10)
    assert got.to_dict()["i"].tolist() == [0, 1, 2, 3]
    p.destroy()
    h.destroy()
    return got


# one region-backed frame, PYMIZU_PV_MAX live exports: the registry fills
h1, p1 = foreign_pair()
h1.send(big_frame())
f = p1.recv(10)
assert type(f.to_dict()["i"].base).__name__ == "_ShmView"
exports = [pa.table(f) for _ in range(_pymizu.PYMIZU_PV_MAX)]

# a registered export's unmodified round trip stages the whole-frame REF
src = f.to_dict()["i"].base
rc0 = src.refcount
got = roundtrip(exports[0])
assert src.refcount == rc0 + 1
assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
del got

# the table full, the next export's record drops: its round trip copies
h2, p2 = foreign_pair()
h2.send(big_frame())
f2 = p2.recv(10)
extra_t = pa.table(f2)
esrc = f2.to_dict()["i"].base
erc0 = esrc.refcount
got = roundtrip(extra_t)
assert esrc.refcount == erc0
assert esrc.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
p2.destroy()
h2.destroy()
p1.destroy()
h1.destroy()
print("OK")
"""


def test_provenance_polars_short_strings_by_value():
    # an all-inline (<= 12B) string column verifies by value and shares no
    # buffer with its acquisition. Explicit hit retention keeps the export
    # and mapping alive through the write, so whole and per-column REFs both
    # accept it without relying on the outgoing columns to pin the record.
    pl = pytest.importorskip("polars")
    n = 20003
    vals = [f"s{k % 100}" for k in range(n)]

    def short_frame(caps):
        h1, p1 = foreign_pair(caps=caps)
        h1.send(
            pa.table(
                {"i": pa.array(range(n), type=pa.int32()), "s": pa.array(vals)}
            )
        )
        f = p1.recv(10)
        return h1, p1, f, pl.DataFrame(f)

    # whole-frame: the by-value column REFs with the rest
    h1, p1, f, df = short_frame(CAPS_R)
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    h2, p2 = foreign_pair(caps=CAPS_R)
    h2.send(df)
    got = p2.recv(10)
    assert got.to_dict()["s"] == vals
    assert src.refcount == rc0 + 1
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()

    # per-column beside i: both hits retain one acquisition
    h1, p1, f, df = short_frame(CAPS_R_REF)
    df = df.with_columns((pl.col("i") + 1).alias("j")).select(["i", "s", "j"])
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    h2.send(df)
    got = p2.recv(10)
    assert src.refcount == rc0 + 1  # i and s both remote, one deduped hold
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    d = got.to_dict()
    assert d["s"] == vals
    assert d["j"][1:4].tolist() == [2, 3, 4]
    del d, got
    gc.collect()
    assert src.refcount == rc0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()

    # per-column alone on its export: i recomputed, so only the by-value
    # string matches. Its retained acquisition carries the remote write even
    # though none of the outgoing columns shares the export's buffers.
    h1, p1, f, df0 = short_frame(CAPS_R_REF)
    df = df0.with_columns((pl.col("i") * 2).alias("i"))
    src = f.to_dict()["i"].base
    rc0 = src.refcount
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    h2.send(df)
    got = p2.recv(10)
    assert got.to_dict()["s"] == vals
    assert got.to_dict()["i"][1:4].tolist() == [2, 4, 6]
    assert src.refcount == rc0 + 1
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    del got
    gc.collect()
    assert src.refcount == rc0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()


def test_region_frame_scalar_string_column_reemits():
    # a 1-row region-backed frame's string column (FCOL_STR64, n == 1)
    # re-emits through the 'I' writer's MIZS-block walk — the valid and
    # NA lanes alike; a masked region bool column walks its bitmap
    t = pa.table(
        {
            "s": pa.array([None], type=pa.utf8()),
            "p": pa.array(["y" * 40000]),
            "b": pa.array([None], type=pa.bool_()),
        }
    )
    h, p = same_pair()
    try:
        h.send(pymizu.Frame.from_arrow(t))
        f = p.recv(10)
        assert f.to_dict()["p"] == ["y" * 40000]
        out = _pymizu._read_stream(_pymizu._write_stream(f))
        d = out.to_dict()
        assert d["s"] == [None]
        assert d["p"] == ["y" * 40000]
        assert d["b"].tolist() == [-(2**31)]
    finally:
        p.destroy()
        h.destroy()


def test_provenance_remote_leaf_two_digit_index():
    # a remote leaf's path index past one digit: the [10] column's
    # resolution walks the identifier's digit loop
    pl = pytest.importorskip("polars")
    cols = {
        f"c{k}": pa.array(range(20000), type=pa.int32()) for k in range(10)
    }
    h1, p1 = foreign_pair(caps=CAPS_R_REF)
    h1.send(pa.table(cols))
    f = p1.recv(10)
    df = pl.DataFrame(f).with_columns((pl.col("c0") * 2).alias("c0"))
    src = f.to_dict()["c1"].base
    rc0 = src.refcount
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    h2.send(df)
    got = p2.recv(10)
    assert src.refcount == rc0 + 1
    assert src.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
    d = got.to_dict()
    # the [10] remote column: the source region's refcount word, exact
    assert d["c9"].base.refcount == src.refcount
    assert d["c9"][1:4].tolist() == [1, 2, 3]
    assert d["c0"][1:4].tolist() == [2.0, 4.0, 6.0]
    del d, got
    gc.collect()
    assert src.refcount == rc0
    h2.destroy()
    p2.destroy()
    p1.destroy()
    h1.destroy()
