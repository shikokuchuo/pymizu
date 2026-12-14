"""Frame.from_arrow(): the opt-in zero-copy frame path for Python-to-Python
channels — buffer adoption at construction (nulls included), null fidelity
on the adopted state per reader, the copy arms (type-forced, chunk- and
slice-forced), the pickle fallback below the zero-copy floor, and the
decline surface (unsupported types name their column; malformed producer
geometry is never silently trusted)."""

import gc
import operator
import os
import pickle
import struct
import warnings

import pytest
from tests.helpers import (
    CAPS_R,
    CAPS_R_TASKREF,
    RawArrowStream,
    _ArrowArrayStream,
    _ArrowSchema,
    foreign_pair,
    kill_and_reap,
)

import pymizu
from pymizu import _pymizu

pa = pytest.importorskip("pyarrow", reason="pyarrow not installed")
np = pytest.importorskip("numpy", reason="numpy not installed")

CAPS_TSNLESS = CAPS_R_TASKREF
CAPS_U64_LESS = CAPS_TSNLESS | _pymizu.MIZU_CAP_MIZL_TSN


def same_pair():
    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(h.token)
    p.ready_set()
    assert h.ready_wait(10)
    return h, p


def big_table(n=None):
    """One column per adopted kind, every tenth value null, past the
    zero-copy floor by default."""
    if n is None:
        n = max(
            20000, 4 * _pymizu.MIZU_ZC_FLOOR // np.dtype(np.float64).itemsize
        )
        assert n * np.dtype(np.float64).itemsize > _pymizu.MIZU_ZC_FLOOR

    def maybe(vals, k):
        return None if k % 10 == 0 else vals

    return pa.table(
        {
            "x": pa.array([maybe(k * 0.5, k) for k in range(n)]),
            "i": pa.array([maybe(k, k) for k in range(n)], type=pa.int32()),
            "l": pa.array([maybe(k, k) for k in range(n)], type=pa.int64()),
            # uint8 stays null-free: Arrow nulls cannot cross in a uint8
            # column (R raw vectors have no NA — the batch check declines)
            "u": pa.array([k % 251 for k in range(n)], type=pa.uint8()),
            "s": pa.array([maybe(f"s{k % 100}", k) for k in range(n)]),
            "f": pa.array(
                [maybe(["u", "v", "w"][k % 3], k) for k in range(n)]
            ).dictionary_encode(),
            "d": pa.array(
                [maybe(19000 + k, k) for k in range(n)], type=pa.date32()
            ),
            "t": pa.array(
                [maybe(1700000000000000 + k, k) for k in range(n)],
                type=pa.timestamp("us"),
            ),
            "dur": pa.array(
                [maybe(1000 + k, k) for k in range(n)],
                type=pa.duration("us"),
            ),
        }
    )


def test_from_arrow_adopts_single_batch():
    f = pymizu.Frame.from_arrow(big_table())
    dbg = _pymizu._frame_debug(f)
    # every column of a single-batch table adopts; one hold, one ref each;
    # only the null-free uint8 column sets known_free
    assert all(dbg["adopted"])
    assert dbg["known_free"] == tuple(
        c == "u" for c in big_table().column_names
    )
    assert dbg["hold_refs"] == len(big_table().column_names)


def test_from_arrow_repeated_exports():
    # repeat exports serve the recorded null counts — the producer's for
    # adopted columns, the build's for copied ones — and the cached NUL
    # name store, never re-walking a bitmap; exact every time
    f = pymizu.Frame.from_arrow(big_table())
    f2 = pymizu.Frame.from_arrow(
        pa.Table.from_batches(big_table().to_batches(max_chunksize=10000))
    )
    names = big_table().column_names
    for _ in range(3):
        for src in (f, f2):
            t = pa.table(src)
            assert t.schema.names == names
            for c in names:
                assert t.column(c).null_count == (0 if c == "u" else 2000)
            assert t.column("i").slice(0, 3).to_pylist() == [None, 1, 2]
            assert t.column("s").slice(0, 3).to_pylist() == [None, "s1", "s2"]


def test_from_arrow_null_fidelity_readers():
    f = pymizu.Frame.from_arrow(big_table())
    # to_dict: None / NaN / NaT at null slots, never garbage or a sentinel
    d = f.to_dict()
    assert np.isnan(d["x"][0]) and d["x"][1] == 0.5
    assert np.isnan(d["i"][0]) and d["i"][1] == 1
    assert d["l"][0] == -(2**63) and d["l"][1] == 1  # int64 has no NA form
    assert d["s"][0] is None and d["s"][1] == "s1"
    assert d["f"][0] is None and d["f"][1] == "v"
    assert np.isnat(d["d"][0]) and d["d"][1] == np.datetime64("2022-01-09")
    assert np.isnat(d["t"][0]) and d["t"][1] == np.datetime64(
        "2023-11-14T22:13:20.000001"
    )
    assert np.isnat(d["dur"][0]) and d["dur"][1] == np.timedelta64(1001, "us")
    # the Arrow export (pre-send): null-for-null against the source
    t = pa.table(f)
    src = big_table()
    for c in t.column_names:
        assert t.column(c).null_count == src.column(c).null_count


def test_from_arrow_pickle_preserves_nulls():
    f = pymizu.Frame.from_arrow(big_table())
    f2 = pickle.loads(pickle.dumps(f))
    with pytest.warns(RuntimeWarning, match="NA_integer64_"):
        d = f2.to_dict()
    assert np.isnan(d["x"][0]) and d["x"][1] == 0.5
    assert np.isnan(d["i"][0]) and d["i"][1] == 1
    assert d["s"][0] is None and d["s"][1] == "s1"
    assert d["f"][0] is None and d["f"][1] == "v"
    # the rebuilt frame is copy-backed (no adoption, no hold)
    dbg = _pymizu._frame_debug(f2)
    assert not any(dbg["adopted"]) and dbg["hold_refs"] is None


def test_export_nullfree_scan_memoizes():
    # a copy-backed frame's first export scans value columns for nulls;
    # the clean verdict memoizes as known_free, so every later export
    # (each send re-exports) skips the per-element walk
    f = pickle.loads(
        pickle.dumps(
            pymizu.Frame.from_arrow(
                pa.table(
                    {
                        "x": pa.array(np.arange(1000, dtype=np.float64)),
                        "i": pa.array(np.arange(1000, dtype=np.int32)),
                        "y": pa.array([1.5, None] * 500),
                    }
                )
            )
        )
    )
    assert _pymizu._frame_debug(f)["known_free"] == (False, False, False)
    t = pa.table(f)
    assert [c.null_count for c in t.columns] == [0, 0, 500]
    assert _pymizu._frame_debug(f)["known_free"] == (True, True, False)
    t2 = pa.table(f)
    assert [c.null_count for c in t2.columns] == [0, 0, 500]
    assert t2.column("y").slice(0, 3).to_pylist() == [1.5, None, 1.5]


def test_export_double_na_quiet_forms_and_nan_payload():
    bits = [
        0x7FF00000000007A2,
        0x7FF80000000007A2,
        0x7FF8000000001234,
        0x3FF0000000000000,
    ]
    values = np.array(bits, dtype=np.uint64).view(np.float64)
    f = pickle.loads(
        pickle.dumps(
            pymizu.Frame.from_arrow(
                pa.table({"x": pa.array(values, type=pa.float64())})
            )
        )
    )
    out = pa.table(f).column("x").chunk(0)
    assert out.null_count == 2
    assert out[:3].to_pylist()[:2] == [None, None]
    assert np.isnan(out[2].as_py()) and out[3].as_py() == 1.0
    assert np.frombuffer(out.buffers()[1], dtype=np.uint64).tolist() == bits


@pytest.mark.parametrize("n", [63, 64, 65])
def test_export_sentinel_validity_word_boundaries(n):
    null_at = {0, n - 1}
    if n >= 64:
        null_at.add(63)
    indices = sorted(null_at)
    i32 = np.arange(n, dtype=np.int32)
    i64 = np.arange(n, dtype=np.int64)
    bits = np.full(n, 0x3FF0000000000000, dtype=np.uint64)
    i32[indices] = -(2**31)
    i64[indices] = -(2**63)
    bits[indices] = 0x7FF00000000007A2
    f = pickle.loads(
        pickle.dumps(
            pymizu.Frame.from_arrow(
                pa.table(
                    {
                        "i": pa.array(i32),
                        "l": pa.array(i64),
                        "x": pa.array(bits.view(np.float64)),
                    }
                )
            )
        )
    )
    expected = bytearray((n + 7) // 8)
    for i in range(n):
        if i not in null_at:
            expected[i // 8] |= 1 << (i % 8)
    out = pa.table(f)
    for name in out.column_names:
        col = out.column(name).chunk(0)
        assert col.null_count == len(null_at)
        assert [
            i for i, v in enumerate(col.to_pylist()) if v is None
        ] == indices
        valid = col.buffers()[0]
        assert valid is not None
        assert np.frombuffer(
            valid, dtype=np.uint8, count=len(expected)
        ).tobytes() == bytes(expected)


def test_from_arrow_mixed_frame():
    # adopted nullable double + copied bool + adopted utf8 with nulls
    t = pa.table(
        {
            "x": pa.array([1.5, None, 3.5]),
            "b": pa.array([True, None, False]),
            "s": pa.array(["a", None, "c"]),
        }
    )
    f = pymizu.Frame.from_arrow(t)
    dbg = _pymizu._frame_debug(f)
    assert dbg["adopted"] == (True, False, True)
    assert dbg["hold_refs"] == 2
    d = f.to_dict()
    # the LGL copy with nulls is the int32-with-sentinel form
    assert d["b"].tolist() == [1, -(2**31), 0]
    assert np.isnan(d["x"][1]) and d["s"][1] is None
    out = pa.table(f)
    assert out.schema.field("b").type == pa.bool_()
    assert [c.null_count for c in out.columns] == [1, 1, 1]


def test_from_arrow_masked_columns_foreign_send():
    """A Frame.from_arrow send on a foreign channel honors the adopted
    columns' validity bitmaps: every masked kind round-trips its nulls
    (the 'I' frame emit keyed on the data slots alone before — garbage at
    nulls)."""
    from tests.helpers import foreign_pair

    t = pa.table(
        {
            "x": pa.array([1.5, None, 3.5]),
            "i": pa.array([1, None, 3], type=pa.int32()),
            "l": pa.array([1, None, 3], type=pa.int64()),
            "s": pa.array(["a", None, "c"]),
            "f": pa.array(["u", None, "w"]).dictionary_encode(),
            "d": pa.array([19000, None, 19002], type=pa.date32()),
            "t": pa.array(
                [1700000000000000, None, 1700000000000002],
                type=pa.timestamp("us"),
            ),
            "dur": pa.array([1000, None, 1002], type=pa.duration("us")),
        }
    )
    h, p = foreign_pair(caps=CAPS_R)
    assert h.send(pymizu.Frame.from_arrow(t)) is None
    with pytest.warns(RuntimeWarning, match="NA_integer64_"):
        d = p.recv(30).to_dict()
    h.destroy()
    p.destroy()
    assert np.isnan(d["x"][1]) and d["x"][0] == 1.5
    assert np.isnan(d["i"][1]) and d["i"][0] == 1
    assert d["l"][1] == -(2**63) and d["l"][0] == 1  # the int64 sentinel
    assert d["s"][1] is None and d["s"][0] == "a"
    assert d["f"][1] is None and d["f"][0] == "u"
    assert np.isnat(d["d"][1])
    assert np.isnat(d["t"][1])
    assert np.isnat(d["dur"][1])


def test_from_arrow_null_count_unknown_and_known_free():
    # a crafted null_count = -1 column adopts and reads by its bitmap
    buf_valid = pa.py_buffer(bytes([0b0101]))
    buf_vals = pa.py_buffer(np.array([10, 20, 30, 40], dtype=np.int32))
    arr = pa.Array.from_buffers(
        pa.int32(), 4, [buf_valid, buf_vals], null_count=-1
    )
    f = pymizu.Frame.from_arrow(pa.table({"i": arr}))
    dbg = _pymizu._frame_debug(f)
    assert dbg["adopted"] == (True,) and dbg["known_free"] == (False,)
    got = f.to_dict()["i"].tolist()
    assert got[0] == 10 and got[2] == 30
    assert np.isnan(got[1]) and np.isnan(got[3])
    assert pa.table(f).column("i").null_count == 2
    # a null-free column sets known_free (the export skips its scan)
    f2 = pymizu.Frame.from_arrow(
        pa.table({"i": pa.array([1, 2, 3], type=pa.int32())})
    )
    assert _pymizu._frame_debug(f2)["known_free"] == (True,)
    assert pa.table(f2).column("i").null_count == 0


def test_from_arrow_producer_death():
    gc.collect()
    base = pa.total_allocated_bytes()
    t = big_table()
    f = pymizu.Frame.from_arrow(t)
    del t
    gc.collect()
    # the adoption hold keeps the producer's buffers alive
    assert pa.total_allocated_bytes() > base
    d = f.to_dict()
    assert d["s"][1] == "s1" and np.isnan(d["x"][0])
    h, p = same_pair()
    h.send(f)
    g = p.recv(10)
    assert type(g.to_dict()["x"].base).__name__ == "_ShmView"
    assert pa.table(g).column("i").null_count == 2000
    assert pa.table(f).column("s").null_count == 2000
    p.destroy()
    h.destroy()
    del f, g, d
    gc.collect()
    assert pa.total_allocated_bytes() <= base + 4096


def test_from_arrow_midstream_failure_releases():
    base = pa.total_allocated_bytes()

    def gen():
        yield pa.record_batch([pa.array([1.5] * 100000)], ["x"])
        raise RuntimeError("boom")

    reader = pa.RecordBatchReader.from_batches(
        pa.schema([("x", pa.float64())]), gen()
    )
    with pytest.raises(pymizu.MizuError, match="the Arrow stream failed"):
        pymizu.Frame.from_arrow(reader)
    del reader
    gc.collect()
    assert pa.total_allocated_bytes() <= base + 4096


def test_from_arrow_build_failure_releases_both_arms():
    # column 0 adopts, column 1's conversion warning errors mid-build (a
    # sliced — copy-arm — masked int32 with a genuine INT32_MIN)
    base = pa.total_allocated_bytes()
    t = pa.table(
        {
            "x": pa.array([1.5] * 100000),
            "i": pa.array([0] + [-(2**31), None] * 50000, type=pa.int32())[1:],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="NA_integer_ in R"):
            pymizu.Frame.from_arrow(t)
    del t
    gc.collect()
    assert pa.total_allocated_bytes() <= base + 4096


def test_from_arrow_roundtrip_all_kinds():
    f = pymizu.Frame.from_arrow(big_table())
    h, p = same_pair()
    h.send(f)
    g = p.recv(10)
    # region-backed past the zero-copy floor
    d = g.to_dict()
    assert type(d["x"].base).__name__ == "_ShmView"
    out = pa.table(g)
    src = big_table()
    for c in src.column_names:
        assert out.column(c).null_count == src.column(c).null_count
    assert out.column("i").slice(0, 3).to_pylist() == [None, 1, 2]
    assert out.column("s")[1].as_py() == "s1"
    assert out.column("f")[1].as_py() == "v"
    assert out.column("d")[1] == src.column("d")[1]
    p.destroy()
    h.destroy()


def test_from_arrow_echo_peer():
    # the spawned-peer harness: the region handoff between real processes
    peer = """
import pymizu
while True:
    x = ch.recv()
    if x is pymizu.CLOSED or x is pymizu.PEER_GONE:
        break
    ch.send(x)
"""
    f = pymizu.Frame.from_arrow(big_table())
    with pymizu.Channel.create(peer) as ch:
        ch.send(f)
        g = ch.recv(timeout=10)
        assert type(g.to_dict()["x"].base).__name__ == "_ShmView"
        out = pa.table(g)
        assert out.column("i").null_count == 2000
        assert out.column("i").slice(0, 3).to_pylist() == [None, 1, 2]


def test_from_arrow_double_send():
    f = pymizu.Frame.from_arrow(big_table())
    h, p = same_pair()
    h.send(f)
    g1 = p.recv(10)
    h.send(f)
    g2 = p.recv(10)
    assert type(g1.to_dict()["x"].base).__name__ == "_ShmView"
    assert type(g2.to_dict()["x"].base).__name__ == "_ShmView"
    assert pa.table(g1).column("i").null_count == 2000
    assert pa.table(g2).column("i").null_count == 2000
    p.destroy()
    h.destroy()


def test_from_arrow_chunked_reader_copy_path():
    # a chunked RecordBatchReader: per-column concat across batch boundaries
    b1 = pa.record_batch(
        [pa.array([1, None, 3], type=pa.int32()), pa.array(["a", "b", None])],
        names=["i", "s"],
    )
    b2 = pa.record_batch(
        [pa.array([None, 5], type=pa.int32()), pa.array([None, "e"])],
        names=["i", "s"],
    )
    reader = pa.RecordBatchReader.from_batches(
        pa.schema([("i", pa.int32()), ("s", pa.utf8())]), [b1, b2]
    )
    f = pymizu.Frame.from_arrow(reader)
    dbg = _pymizu._frame_debug(f)
    assert not any(dbg["adopted"]) and dbg["hold_refs"] is None
    d = f.to_dict()
    got = d["i"].tolist()
    assert got[0] == 1 and got[2] == 3 and got[4] == 5
    assert np.isnan(got[1]) and np.isnan(got[3])
    assert d["s"] == ["a", "b", None, None, "e"]
    out = pa.table(f)
    assert out.column("i").null_count == 2
    assert out.column("s").null_count == 2
    # combine_chunks() is the route back to the adopt path
    t = pa.table({"i": pa.chunked_array([b1.column(0), b2.column(0)])})
    f2 = pymizu.Frame.from_arrow(t.combine_chunks())
    assert _pymizu._frame_debug(f2)["adopted"] == (True,)


def test_from_arrow_polars_dataframe():
    pl = pytest.importorskip("polars")
    df = pl.DataFrame(
        {"x": [1.5, None, 3.5], "s": ["a", None, "c"], "i": [1, None, 3]}
    )
    f = pymizu.Frame.from_arrow(df)
    d = f.to_dict()
    assert np.isnan(d["x"][1]) and d["x"][0] == 1.5
    assert d["s"] == ["a", None, "c"]
    # polars ints export as Int64: the masked null is the int64 NA form
    assert d["i"][1] == -(2**63) and d["i"][0] == 1
    out = pa.table(f)
    assert [c.null_count for c in out.columns] == [1, 1, 1]


def test_from_arrow_duckdb_relation():
    duckdb = pytest.importorskip("duckdb")
    rel = duckdb.sql(
        "select * from (values (1, 'a'), (2, 'b')) as t(i, s)"
    ).arrow()
    f = pymizu.Frame.from_arrow(rel)
    assert f.to_dict()["s"] == ["a", "b"]


def test_from_arrow_edge_cases():
    f = pymizu.Frame.from_arrow(
        pa.table(
            {
                "i": pa.array([], type=pa.int32()),
                "s": pa.array([], type=pa.utf8()),
                "d": pa.DictionaryArray.from_arrays(
                    pa.array([], type=pa.int32()), pa.array([], type=pa.utf8())
                ),
            }
        )
    )
    assert len(f) == 0
    d = f.to_dict()
    assert len(d["i"]) == 0 and d["s"] == [] and d["d"] == []
    f = pymizu.Frame.from_arrow(
        pa.table({"i": pa.array([None, None, None], type=pa.int32())})
    )
    assert all(np.isnan(v) for v in f.to_dict()["i"].tolist())
    assert pa.table(f).column("i").null_count == 3
    # a sliced table: the per-column copy path, values still exact
    t = pa.table(
        {
            "i": pa.array(range(100), type=pa.int32()),
            "s": pa.array([f"s{k}" for k in range(100)]),
        }
    ).slice(20)
    f = pymizu.Frame.from_arrow(t)
    assert not any(_pymizu._frame_debug(f)["adopted"])
    d = f.to_dict()
    assert len(f) == 80
    assert d["i"][:3].tolist() == [20, 21, 22]
    assert d["s"][:3] == ["s20", "s21", "s22"]


def test_from_arrow_below_floor_pickles():
    t = pa.table(
        {
            "x": pa.array([1.5, None, 3.5]),
            "i": pa.array([1, None, 3], type=pa.int32()),
            "s": pa.array(["a", None, "c"]),
        }
    )
    f = pymizu.Frame.from_arrow(t)
    assert all(_pymizu._frame_debug(f)["adopted"])
    h, p = same_pair()
    h.send(f)
    g = p.recv(10)
    d = g.to_dict()
    assert type(d["x"]).__name__ != "_ShmView"  # a pickle copy
    assert np.isnan(d["x"][1]) and d["x"][0] == 1.5
    assert np.isnan(d["i"][1]) and d["i"][0] == 1
    assert d["s"] == ["a", None, "c"]
    p.destroy()
    h.destroy()


def test_from_arrow_conversions_not_declines():
    # half_float / string_view are conversions (copies), not declines;
    # uint64 keeps its dtype verbatim (adopted like the other exact kinds)
    t = pa.table(
        {
            "u": pa.array([1, 2, 3], type=pa.uint64()),
            "e": pa.array([1.5, 2.5, 3.5], type=pa.float16()),
            "v": pa.array(["a", "b", "c"], type=pa.string_view()),
            "I": pa.array([1, None, 3], type=pa.uint32()),
            "c": pa.array([1, 2, 3], type=pa.int8()),
            "U": pa.array(["a", None, "c"], type=pa.large_utf8()),
            "n": pa.array([1000, None, 250000], type=pa.duration("ns")),
        }
    )
    f = pymizu.Frame.from_arrow(t)
    # the conversions copy; uint64 and duration[ns] adopt verbatim
    dbg = _pymizu._frame_debug(f)
    assert dbg["adopted"] == (True, False, False, False, False, False, True)
    d = f.to_dict()
    assert d["u"].dtype == np.uint64 and d["u"].tolist() == [1, 2, 3]
    assert d["e"].dtype == np.float64 and d["e"].tolist() == [1.5, 2.5, 3.5]
    assert d["v"] == ["a", "b", "c"]
    assert d["I"].dtype == np.float64 and np.isnan(d["I"][1])
    assert d["c"].tolist() == [1, 2, 3]
    assert d["U"] == ["a", None, "c"]
    # duration[ns] keeps its counts verbatim, NaT at the null
    assert dbg["units"][-1] == "n"
    assert d["n"].dtype == np.dtype("timedelta64[ns]")
    assert d["n"][0] == np.timedelta64(1000, "ns")
    assert np.isnat(d["n"][1])
    assert d["n"][2] == np.timedelta64(250000, "ns")
    out = pa.table(f)
    assert out.schema.field("u").type == pa.uint64()
    assert out.schema.field("v").type == pa.large_string()
    assert out.schema.field("n").type == pa.duration("ns")


def test_copy_backed_strings_export_large_string():
    pa = pytest.importorskip("pyarrow")
    vals = ["a", None, "héllo", ""]
    adopted = pymizu.Frame.from_arrow(pa.table({"s": pa.array(vals)}))
    copied = pymizu.Frame.from_arrow(
        pa.table({"s": pa.chunked_array([vals[:2], vals[2:]])})
    )
    empty = pymizu.Frame.from_arrow(pa.table({"s": pa.array([], pa.string())}))
    assert _pymizu._frame_debug(adopted)["adopted"] == (True,)
    assert _pymizu._frame_debug(copied)["adopted"] == (False,)
    for f, want in ((adopted, vals), (copied, vals), (empty, [])):
        for _ in range(2):  # the widened offsets build once and are reused
            col = pa.table(f).column("s")
            assert col.type == pa.large_string()
            assert col.to_pylist() == want
    out = pa.table(copied)
    del adopted, copied, empty, f
    gc.collect()
    assert out.column("s").to_pylist() == vals


def ns_table(n=20000):
    """Sub-µs-fraction ns columns past the zero-copy floor."""
    assert n * np.dtype(np.int64).itemsize > _pymizu.MIZU_ZC_FLOOR
    return pa.table(
        {
            "t": pa.array(
                [1700000000123456789, None, -3600000000001]
                + [1700000000000000000 + k for k in range(3, n)],
                type=pa.timestamp("ns", tz="America/New_York"),
            ),
            "u": pa.array(
                [90, None, 86400000000000] + list(range(3, n)),
                type=pa.duration("ns"),
            ),
            "x": pa.array([k * 0.5 for k in range(n)]),
        }
    )


def test_from_arrow_ns_verbatim_construction():
    # timestamp[ns]/duration[ns] adopt verbatim: the counts, the unit and
    # the tzone ride the column — no double-second rescale anywhere
    f = pymizu.Frame.from_arrow(ns_table())
    dbg = _pymizu._frame_debug(f)
    assert dbg["adopted"] == (True, True, True)
    assert dbg["units"] == ("n", "n", None)
    d = f.to_dict()
    assert d["t"].dtype == np.dtype("datetime64[ns]")
    assert d["t"][0] == np.datetime64(1700000000123456789, "ns")
    assert np.isnat(d["t"][1])
    assert d["t"][2] == np.datetime64(-3600000000001, "ns")
    assert d["u"].dtype == np.dtype("timedelta64[ns]")
    assert d["u"][0] == np.timedelta64(90, "ns")
    assert np.isnat(d["u"][1])
    assert d["u"][2] == np.timedelta64(86400000000000, "ns")
    out = pa.table(f)
    assert out.schema.field("t").type == pa.timestamp(
        "ns", tz="America/New_York"
    )
    assert out.schema.field("u").type == pa.duration("ns")
    src = ns_table()
    for c in src.column_names:
        assert out.column(c).null_count == src.column(c).null_count


def test_from_arrow_ns_wire_verbatim():
    # past the zero-copy floor the ns columns cross as INT64+tscale MIZL
    # leaves and read back verbatim (the debug surface's units are the
    # leaf-form proof: 'n' arrives only off an INT64+tscale leaf)
    f = pymizu.Frame.from_arrow(ns_table())
    h, p = same_pair()
    h.send(f)
    g = p.recv(10)
    assert _pymizu._frame_debug(g)["units"] == ("n", "n", None)
    d = g.to_dict()
    assert type(d["x"].base).__name__ == "_ShmView"  # region-backed
    assert d["t"].dtype == np.dtype("datetime64[ns]")
    assert d["t"][0] == np.datetime64(1700000000123456789, "ns")
    assert d["u"][2] == np.timedelta64(86400000000000, "ns")
    out = pa.table(g)
    assert out.schema.field("t").type == pa.timestamp(
        "ns", tz="America/New_York"
    )
    assert out.schema.field("u").type == pa.duration("ns")
    assert out.column("t").null_count == 1
    p.destroy()
    h.destroy()


def test_from_arrow_ns_echo_peer():
    peer = """
import pymizu
while True:
    x = ch.recv()
    if x is pymizu.CLOSED or x is pymizu.PEER_GONE:
        break
    ch.send(x)
"""
    f = pymizu.Frame.from_arrow(ns_table())
    with pymizu.Channel.create(peer) as ch:
        ch.send(f)
        g = ch.recv(timeout=10)
        assert _pymizu._frame_debug(g)["units"][:2] == ("n", "n")
        d = g.to_dict()
        assert d["t"][0] == np.datetime64(1700000000123456789, "ns")
        assert pa.table(g).column("t").null_count == 1


def test_from_arrow_ns_skew_fallback():
    # a peer ident without MIZU_CAP_MIZL_TSN (the test-only _ident
    # override): the write takes the REAL-seconds fallback — the peer reads
    # µs-rounded values, no error
    f = pymizu.Frame.from_arrow(ns_table())
    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(
        h.token, _ident=(_pymizu.MIZU_LANG_PYTHON, CAPS_TSNLESS)
    )
    p.ready_set()
    assert h.ready_wait(10)
    assert h.send(f) is None
    g = p.recv(10)
    assert _pymizu._frame_debug(g)["units"] == ("u", "u", None)
    d = g.to_dict()
    assert d["t"].dtype == np.dtype("datetime64[us]")
    assert d["t"][0] == np.datetime64(round(1700000000123456789 * 1e-3), "us")
    assert np.isnat(d["t"][1])
    assert d["u"].dtype == np.dtype("timedelta64[us]")
    out = pa.table(g)
    assert out.schema.field("t").type == pa.timestamp(
        "us", tz="America/New_York"
    )
    assert out.schema.field("u").type == pa.duration("us")
    p.destroy()
    h.destroy()


def test_from_arrow_sm_verbatim():
    # the s/m corollary: second/millisecond columns adopt verbatim and
    # surface at their own unit (no coerced µs); a far-future timestamp[s]
    # past 9e18 µs round-trips exactly, copy arm included
    t = pa.table(
        {
            "s": pa.array([1 << 60, None, 1700000000], type=pa.timestamp("s")),
            "m": pa.array([1700000000000, None, 60], type=pa.timestamp("ms")),
        }
    )
    f = pymizu.Frame.from_arrow(t)
    dbg = _pymizu._frame_debug(f)
    assert dbg["adopted"] == (True, True)
    assert dbg["units"] == ("s", "m")
    d = f.to_dict()
    assert d["s"].dtype == np.dtype("datetime64[s]")
    assert d["s"][0] == np.datetime64(1 << 60, "s")
    assert np.isnat(d["s"][1])
    assert d["m"].dtype == np.dtype("datetime64[ms]")
    assert d["m"][0] == np.datetime64(1700000000000, "ms")
    out = pa.table(f)
    assert out.schema.field("s").type == pa.timestamp("s")
    assert out.schema.field("m").type == pa.timestamp("ms")
    # the copy arm (a chunked reader) is verbatim too
    b1 = pa.record_batch(
        [pa.array([1 << 60, None], type=pa.timestamp("s"))], names=["s"]
    )
    b2 = pa.record_batch([pa.array([0], type=pa.timestamp("s"))], names=["s"])
    reader = pa.RecordBatchReader.from_batches(
        pa.schema([("s", pa.timestamp("s"))]), [b1, b2]
    )
    f2 = pymizu.Frame.from_arrow(reader)
    dbg2 = _pymizu._frame_debug(f2)
    assert not any(dbg2["adopted"]) and dbg2["units"] == ("s",)
    d2 = f2.to_dict()
    assert d2["s"][0] == np.datetime64(1 << 60, "s")
    assert np.isnat(d2["s"][1])


def test_from_arrow_ns_pickle():
    # below the zero-copy floor the pickle form carries the unit; an
    # old-form pickle (no unit element) restores as µs
    f = pymizu.Frame.from_arrow(
        pa.table(
            {
                "t": pa.array(
                    [1700000000123456789, None], type=pa.timestamp("ns")
                ),
                "u": pa.array([90, None], type=pa.duration("ns")),
            }
        )
    )
    h, p = same_pair()
    h.send(f)
    g = p.recv(10)
    d = g.to_dict()
    assert d["t"].dtype == np.dtype("datetime64[ns]")
    assert d["t"][0] == np.datetime64(1700000000123456789, "ns")
    assert d["u"][0] == np.timedelta64(90, "ns")
    p.destroy()
    h.destroy()
    f2 = pickle.loads(pickle.dumps(f))
    assert _pymizu._frame_debug(f2)["units"] == ("n", "n")
    d = f2.to_dict()
    assert d["t"][0] == np.datetime64(1700000000123456789, "ns")
    assert np.isnat(d["u"][1])
    old_ts = _pymizu._frame_rebuild(
        ["t"], [("t", [1700000000000000, None], "UTC")], None
    )
    assert _pymizu._frame_debug(old_ts)["units"] == ("u",)
    assert old_ts.to_dict()["t"].dtype == np.dtype("datetime64[us]")
    old_td = _pymizu._frame_rebuild(["u"], [("T", [1000, None])], None)
    assert old_td.to_dict()["u"].dtype == np.dtype("timedelta64[us]")


def test_from_arrow_ns_edge_cases():
    # an all-null ns column adopts its bitmap; a zero-row column keeps its
    # dtype
    f = pymizu.Frame.from_arrow(
        pa.table({"t": pa.array([None, None, None], type=pa.timestamp("ns"))})
    )
    assert _pymizu._frame_debug(f)["adopted"] == (True,)
    assert all(np.isnat(v) for v in f.to_dict()["t"])
    assert pa.table(f).column("t").null_count == 3
    f = pymizu.Frame.from_arrow(
        pa.table({"t": pa.array([], type=pa.timestamp("ns"))})
    )
    assert len(f) == 0
    assert f.to_dict()["t"].dtype == np.dtype("datetime64[ns]")
    assert pa.table(f).schema.field("t").type == pa.timestamp("ns")


def test_from_arrow_uint64_conversion_boundary():
    # exact at adoption (no conversion, no warning); the warning fires at
    # the loss — a foreign send to a peer without MIZU_CAP_MIZL_U64V (bits
    # 0-5 pass the MIZL gate), on the MIZL-writer and 'I'-writer paths
    # alike. In-range lanes convert exactly to int64; past INT64_MAX rides
    # the int64 NA sentinel, warned at the send and at the sentinel-carrying
    # read
    from tests.helpers import foreign_pair

    t = pa.table({"u": pa.array([2**53 + 1] * 20000, type=pa.uint64())})
    f = pymizu.Frame.from_arrow(t)
    assert f.to_dict()["u"].tolist() == [2**53 + 1] * 20000
    h, p = foreign_pair(caps=CAPS_U64_LESS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert h.send(t) is None
    assert p.recv(30).to_dict()["u"][0] == 2**53 + 1
    t2 = pa.table({"u": pa.array([2**63] * 20000, type=pa.uint64())})
    with pytest.warns(RuntimeWarning, match="beyond"):
        assert h.send(t2) is None
    got = p.recv(30)
    assert got.to_dict()["u"][0] == -(2**63)
    # the Frame's own 'I' emit takes the same conversion
    f2 = pymizu.Frame.from_arrow(t2)
    with pytest.warns(RuntimeWarning, match="beyond"):
        assert h.send(f2) is None
    got = p.recv(30)
    assert got.to_dict()["u"][0] == -(2**63)
    p.destroy()
    h.destroy()


def test_from_arrow_uint64_copy_arms():
    # the uint64 copy arm (adoption declines nulls and offsets): a null
    # reads as NaN in the float64 home, a null-free slice stays exact
    t = pa.table({"u": pa.array([1, None, 3], type=pa.uint64())})
    d = pymizu.Frame.from_arrow(t).to_dict()
    assert d["u"][0] == 1.0 and np.isnan(d["u"][1]) and d["u"][2] == 3.0
    big = pa.array([2**63 + k for k in range(10)], type=pa.uint64())
    d2 = pymizu.Frame.from_arrow(pa.table({"u": big.slice(2, 5)})).to_dict()
    assert d2["u"].dtype == np.uint64
    assert d2["u"].tolist() == [2**63 + k for k in range(2, 7)]


def test_from_arrow_raw_stream_masked_numeric_readers():
    prod = RawArrowStream(
        [
            ("i", "i", [([10, 20, 30], [1, 0, 1])]),
            ("L", "u", [([10, 20, 30], [1, 0, 1])]),
        ]
    )
    d = pymizu.Frame.from_arrow(prod).to_dict()
    for name in ("i", "u"):
        assert d[name].dtype == np.float64
        assert d[name][0] == 10.0
        assert np.isnan(d[name][1])
        assert d[name][2] == 30.0


def test_from_arrow_uint64_nulls_region_roundtrip():
    # a uint64 column with nulls crosses the region tier verbatim: the
    # nulls and the past-int64 lanes survive the receive and re-export
    f = pymizu.Frame.from_arrow(
        pa.table({"u": pa.array([1, None, 2**63] * 30000, type=pa.uint64())})
    )
    h, p = same_pair()
    try:
        h.send(f)
        got = p.recv(10)
        t = pa.table(got)
        assert t.schema.field("u").type == pa.uint64()
        assert t.column("u").null_count == 30000
        assert t.to_pydict()["u"][:3] == [1, None, 2**63]
    finally:
        p.destroy()
        h.destroy()


def test_from_arrow_date64_adopts_and_exports_exactly():
    day = 86400000
    max_day = (2**63 - 1) // day
    values = [0, day, None, 2000000001 * day, max_day * day, -max_day * day]
    f = pymizu.Frame.from_arrow(
        pa.table({"d": pa.array(values, type=pa.date64())})
    )
    assert _pymizu._frame_debug(f)["adopted"] == (True,)
    got = f.to_dict()["d"]
    assert got.dtype == np.dtype("datetime64[D]")
    assert got.view(np.int64).tolist() == [
        0,
        1,
        -(2**63),
        2000000001,
        max_day,
        -max_day,
    ]
    out = pa.table(f).column("d")
    assert out.type == pa.date64()
    assert out.cast(pa.int64()).to_pylist() == values


def test_from_arrow_date64_chunk_and_slice_copy():
    day = 86400000
    max_day = (2**63 - 1) // day
    values = [max_day * day, None, 0, -max_day * day, day]
    sources = [
        pa.table(
            {
                "d": pa.chunked_array(
                    [
                        pa.array(values[:2], type=pa.date64()),
                        pa.array(values[2:], type=pa.date64()),
                    ]
                )
            }
        ),
        pa.table(
            {"d": pa.array([99 * day, *values, 88 * day], type=pa.date64())}
        ).slice(1, len(values)),
    ]
    for source in sources:
        f = pymizu.Frame.from_arrow(source)
        assert _pymizu._frame_debug(f)["adopted"] == (False,)
        assert f.to_dict()["d"].view(np.int64).tolist() == [
            max_day,
            -(2**63),
            0,
            -max_day,
            1,
        ]
        out = pa.table(f).column("d")
        assert out.type == pa.date64()
        assert out.cast(pa.int64()).to_pylist() == values


def test_from_arrow_date64_all_null_and_empty():
    values = np.array([1, -1, 86400001], dtype=np.int64)
    arr = pa.Array.from_buffers(
        pa.date64(), 3, [pa.py_buffer(b"\x00"), pa.py_buffer(values.tobytes())]
    )
    f = pymizu.Frame.from_arrow(pa.table({"d": arr}))
    assert _pymizu._frame_debug(f)["adopted"] == (True,)
    assert np.isnat(f.to_dict()["d"]).all()
    assert pa.table(f).column("d").null_count == 3
    empty = pymizu.Frame.from_arrow(
        pa.table({"d": pa.array([], type=pa.date64())})
    )
    assert len(empty) == 0
    assert empty.to_dict()["d"].dtype == np.dtype("datetime64[D]")
    assert pa.table(empty).schema.field("d").type == pa.date64()


@pytest.mark.parametrize("value", [1, -1, 86400001])
def test_from_arrow_date64_rejects_non_midnight(value):
    with pytest.raises(pymizu.MizuError, match="non-midnight date64"):
        pymizu.Frame.from_arrow(
            pa.table({"d": pa.array([value], type=pa.date64())})
        )


def test_date64_interop_real_days_and_range_validation():
    day = 86400000
    max_day = (2**63 - 1) // day
    values = [0, None, day, 2000000001 * day, max_day * day]
    f = pymizu.Frame.from_arrow(
        pa.table({"d": pa.array(values, type=pa.date64())})
    )
    stream = _pymizu._write_stream(f)
    needle = struct.pack("<d", float(max_day))
    assert stream.count(needle) == 1
    got = _pymizu._read_stream(stream)
    assert pa.table(got).column("d").cast(pa.int64()).to_pylist() == values
    for bad in (max_day + 1, 0.5, float("inf"), float("nan")):
        damaged = stream.replace(needle, struct.pack("<d", bad), 1)
        with pytest.raises(pymizu.MizuError, match="Date"):
            _pymizu._read_stream(damaged)


def test_from_arrow_declines_unsupported_types():
    cases = {
        "bin": pa.array([b"a"], type=pa.binary()),
        "dec": pa.array([1], type=pa.decimal128(10, 2)),
        "tm": pa.array([1], type=pa.time64("us")),
        "lst": pa.array([[1, 2]], type=pa.list_(pa.int32())),
        "stc": pa.array([{"a": 1}], type=pa.struct({"a": pa.int32()})),
    }
    for name, col in cases.items():
        with pytest.raises(pymizu.MizuError, match=f"column '{name}'"):
            pymizu.Frame.from_arrow(pa.table({name: col}))


def test_from_arrow_ordered_dictionary():
    want = ["hi", None, "lo"]
    for it, adopts in [(pa.int32(), True), (pa.int8(), False)]:
        for ordered in (True, False):
            arr = pa.DictionaryArray.from_arrays(
                pa.array([1, None, 0], type=it),
                pa.array(["lo", "hi"]),
                ordered=ordered,
            )
            f = pymizu.Frame.from_arrow(pa.table({"o": arr}))
            assert _pymizu._frame_debug(f)["adopted"] == (adopts,)
            assert f.to_dict()["o"] == want
            for g in (
                f,
                pickle.loads(pickle.dumps(f)),
                _pymizu._read_stream(_pymizu._write_stream(f)),
            ):
                col = pa.table(g).column("o")
                assert col.type.ordered is ordered
                assert col.to_pylist() == want


def test_from_arrow_ordered_dictionary_send_gate():
    arr = pa.DictionaryArray.from_arrays(
        pa.array([1, 0], type=pa.int32()), pa.array(["lo", "hi"]), ordered=True
    )
    f = pymizu.Frame.from_arrow(pa.table({"o": arr}))
    h, p = foreign_pair(CAPS_R)
    with pytest.raises(
        pymizu.DeclinedError, match="ordered factor capability"
    ):
        h.send(f)
    p.destroy()
    h.destroy()
    h, p = foreign_pair(CAPS_R | _pymizu.MIZU_CAP_ORDERED)
    h.send(f)
    assert pa.table(p.recv(5)).column("o").type.ordered
    p.destroy()
    h.destroy()


def test_from_arrow_malformed_offsets_declined():
    # a hand-rolled producer with non-monotonic string offsets is declined
    # at the construction-time validation walk, never silently trusted
    offs = pa.py_buffer(struct.pack("<3i", 0, 4, 2))
    data = pa.py_buffer(b"abcd")
    arr = pa.Array.from_buffers(pa.string(), 2, [None, offs, data])
    with pytest.raises(pymizu.MizuError, match="column 's'.*malformed"):
        pymizu.Frame.from_arrow(pa.table({"s": arr}))


def test_from_arrow_producer_failures():
    with pytest.raises(pymizu.MizuError, match="no __arrow_c_stream__"):
        pymizu.Frame.from_arrow(object())

    class BadExport:
        def __arrow_c_stream__(self):
            raise RuntimeError("no stream today")

    with pytest.raises(pymizu.MizuError, match="no stream today"):
        pymizu.Frame.from_arrow(BadExport())

    # the export raising ImportError names the missing pyarrow
    class NoPyArrow:
        def __arrow_c_stream__(self):
            raise ImportError("No module named 'pyarrow'")

    with pytest.raises(pymizu.MizuError, match="needs pyarrow"):
        pymizu.Frame.from_arrow(NoPyArrow())

    class BadCapsule:
        def __arrow_c_stream__(self):
            return 42

    with pytest.raises(ValueError, match="PyCapsule"):
        pymizu.Frame.from_arrow(BadCapsule())

    # get_schema fails, with and without an error string
    prod = RawArrowStream([("i", "i", [([1], None)])], fail="schema")
    with pytest.raises(pymizu.MizuError, match="Arrow export failed: boom"):
        pymizu.Frame.from_arrow(prod)
    prod = RawArrowStream([("i", "i", [([1], None)])], fail="schema_silent")
    with pytest.raises(pymizu.MizuError, match="unknown error"):
        pymizu.Frame.from_arrow(prod)

    with pytest.raises(pymizu.MizuError, match="not a struct"):
        pymizu.Frame.from_arrow(pa.chunked_array([[1.5, 2.5]]))


def test_from_arrow_dict_index_widths():
    # every dictionary index width: int32 adopts, the rest take the copy
    # arm's per-width reads; the values read back identical
    for it, adopts in [
        (pa.int8(), False),
        (pa.uint8(), False),
        (pa.int16(), False),
        (pa.uint16(), False),
        (pa.int32(), True),
        (pa.uint32(), False),
        (pa.int64(), False),
        (pa.uint64(), False),
    ]:
        arr = pa.DictionaryArray.from_arrays(
            pa.array([0, 1, 0, 1], type=it), pa.array(["a", "b"])
        )
        f = pymizu.Frame.from_arrow(pa.table({"f": arr}))
        assert _pymizu._frame_debug(f)["adopted"] == (adopts,)
        assert f.to_dict()["f"] == ["a", "b", "a", "b"]


def test_from_arrow_sliced_u64_with_nulls():
    # the uint64 copy arm's owned-bitmap form (the adoption's offset gate
    # declines): the null converts to NaN in the float64 home
    big = pa.array([2**63 + 1, 5, None, 7], type=pa.uint64())
    f = pymizu.Frame.from_arrow(pa.table({"u": big}).slice(1))
    assert not any(_pymizu._frame_debug(f)["adopted"])
    d = f.to_dict()["u"]
    assert d[0] == 5.0 and np.isnan(d[1]) and d[2] == 7.0


def test_from_arrow_masked_i64_sentinel_warns():
    # a genuine INT64_MIN on a valid lane is indistinguishable from a null
    # in the masked read — the fused rule's warning, honored as an error
    t = pa.table({"i": pa.array([-(2**63), None], type=pa.int64())})
    f = pymizu.Frame.from_arrow(t)
    with pytest.warns(RuntimeWarning, match="NA_integer64_"):
        assert f.to_dict()["i"].tolist() == [-(2**63), -(2**63)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning, match="NA_integer64_"):
            f.to_dict()


def test_frame_region_stage_malformed_row_names_falls_back():
    # a Frame whose row_names no longer matches the row count: the MIZL
    # stage's blob writer declines it, and the pickle fallback carries the
    # malformed state to the receiver (the row_names getter is live)
    f = _pymizu._frame_rebuild(
        ["a"],
        [("i", list(range(20000)))],
        [f"r{k}" for k in range(20000)],
    )
    f.row_names.pop()
    h, p = same_pair()
    try:
        assert h.send(f) is None
        with pytest.raises(ValueError, match="malformed frame rebuild"):
            p.recv(10)
    finally:
        p.destroy()
        h.destroy()


class UnknownNullsStream(RawArrowStream):
    """Reports null_count = -1 (the C Data Interface's "not yet computed")
    on every column, with the validity bitmap present."""

    def __init__(self, columns):
        super().__init__(columns)
        for _, children, *_ in self._batches:
            for a in children:
                a.null_count = -1


def test_from_arrow_unknown_null_count():
    # a spec-legal producer count of -1: the export serves the popcount,
    # never a bare MemoryError. The producer must stay referenced:
    # the adoption borrows its buffers
    prod = UnknownNullsStream([("g", "x", [([1.5, 2.0, 3.0], [1, 0, 1])])])
    f = pymizu.Frame.from_arrow(prod)
    d = f.to_dict()["x"]
    assert d[0] == 1.5 and d[1] != d[1] and d[2] == 3.0
    t = pa.table(f)
    assert t.column("x").null_count == 1
    assert t.column("x").to_pylist() == [1.5, None, 3.0]


def test_frame_rebuild_rejects_a_surrogate_tz():
    # a crafted pickle state with a lone-surrogate tz raises the
    # malformed-state ValueError, never a SystemError
    f = pymizu.Frame.from_arrow(
        pa.table({"ts": pa.array([0, 1], type=pa.timestamp("us", tz="UTC"))})
    )
    fn, state = f.__reduce__()
    names, columns, rn = state
    kind, payload, tz, unit = columns[0]
    columns[0] = (kind, payload, "bad\udce9tz", unit)
    with pytest.raises(ValueError, match="malformed frame rebuild state"):
        fn(names, columns, rn)


def test_frame_pickle_names_its_own_module():
    assert _pymizu._frame_rebuild.__module__ == "pymizu._pymizu"
    f = _pymizu._frame_rebuild(["a"], [("i", [1])], None)
    assert b"pymizu._pymizu" in pickle.dumps(f, protocol=4)


def test_frame_rebuild_needs_a_three_part_state():
    with pytest.raises(TypeError):
        _pymizu._frame_rebuild(["a"], [("i", [1])])


def test_frame_rebuild_rejects_malformed_states():
    # each malformed shape is the ValueError, never a SystemError
    states = [
        ([], [], None),  # no columns
        (["a"], [], None),  # names/columns length mismatch
        (["a"], [42], None),  # a column that is not a tuple
        (["a"], [("x", [1])], None),  # an unknown kind byte
        (["a", "b"], [("i", [1, 2]), ("i", [1])], None),  # ragged payloads
        (["a"], [("s", [42])], None),  # a non-str in a string column
        (["a"], [("s", ["bad\udce9s"])], None),  # a surrogate string
        (["a"], [("d", [5], ["x"])], None),  # a code outside the levels
        (["a"], [("d", [0], [1])], None),  # a non-str level
        (["a"], [("d", [0], ["bad\udce9l"])], None),  # a surrogate level
        (["a"], [("L", [-1])], None),  # a negative uint64
        (["a"], [("g", ["x"])], None),  # a non-float in an f64 column
        (["a"], [("Z", [1])], None),  # a non-complex in a c128 column
        (["a"], [("C", [256])], None),  # a uint8 out of range
        (["a"], [("b", [1])], None),  # a non-bool in a bool column
        (["a"], [("i", [2**40])], None),  # an int32 overflow
        (["a"], [("M", [1])], None),  # a non-midnight date64
        (["a"], [("M", [86400000, -1])], None),  # a second non-midnight one
        (["a"], [("t", [0], "UTC", "X")], None),  # a bad unit byte
        # duplicate names, adjacent and not
        (["a", "a"], [("i", [1]), ("i", [2])], None),
        (["a", "b", "a"], [("i", [1]), ("i", [2]), ("i", [3])], None),
        (["a"], [("i", [1, 2])], ["r1", 2]),  # a non-str row name
        (["a"], [("i", [1, 2])], ["bad\udce9r", "r2"]),  # a surrogate one
        (["a"], [("i", [1, 2])], [1, "x"]),  # a non-int int row name
        (["a"], [("i", [1, 2])], [1, 2**40]),  # an int32 row name overflow
        (["a"], [("i", [1, 2])], 42),  # row_names neither None nor list
        (["a"], [("i", [1, 2])], [1, 2, 3]),  # a row_names length mismatch
    ]
    for names, columns, rn in states:
        with pytest.raises(ValueError, match="malformed frame rebuild"):
            _pymizu._frame_rebuild(names, columns, rn)


@pytest.mark.parametrize("ncols", [9, 4096])
def test_frame_rebuild_wide_duplicate_names(ncols):
    names = [f"c{i}" for i in range(ncols)]
    columns = [("i", [1])] * ncols
    assert list(_pymizu._frame_rebuild(names, columns, None).names) == names
    for at in (1, ncols // 2, ncols - 1):
        dup = list(names)
        dup[at] = names[0]
        with pytest.raises(ValueError, match="malformed frame rebuild"):
            _pymizu._frame_rebuild(dup, columns, None)


def test_frame_rebuild_bool_column_pickles():
    # a rebuilt bool column stores the NA sentinel without a bitmap: its
    # own pickle form reads the sentinel back out (the reduce's LGL arm)
    f = _pymizu._frame_rebuild(["b"], [("b", [True, None, False])], None)
    _, state = f.__reduce__()
    assert state[1][0] == ("b", struct.pack("<3i", 1, -(2**31), 0))
    g = pickle.loads(pickle.dumps(f))
    assert g.to_dict()["b"].tolist() == [1, -(2**31), 0]


def test_frame_pickle_dict_column_with_nulls():
    # a rebuilt dict column's NA codes (no bitmap) read back as Nones
    f = _pymizu._frame_rebuild(["d"], [("d", [None, 1, 0], ["x", "y"])], None)
    g = pickle.loads(pickle.dumps(f))
    assert g.to_dict()["d"] == [None, "y", "x"]


def test_frame_pickle_int_row_names():
    # int row names rebuild as a buffer; the pickle form packs its lanes
    f = _pymizu._frame_rebuild(["a"], [("i", [1, 2])], [10, 20])
    _, state = f.__reduce__()
    assert state[2] == struct.pack("<2i", 10, 20)
    g = pickle.loads(pickle.dumps(f))
    assert g.row_names.tolist() == [10, 20]


def test_frame_pickle_region_backed():
    # a region-backed frame (a received MIZL read): its pickle form reads
    # the borrowed columns, the str column through the MIZS geometry
    t = pa.table(
        {
            "x": pa.array([k * 0.5 for k in range(20000)]),
            "s": pa.array(
                [None if k % 7 == 0 else f"s{k % 100}" for k in range(20000)]
            ),
        }
    )
    h, p = same_pair()
    try:
        assert h.send(pymizu.Frame.from_arrow(t)) is None
        f = p.recv(10)
    finally:
        p.destroy()
        h.destroy()
    g = pickle.loads(pickle.dumps(f))
    d = g.to_dict()
    assert d["x"][5] == 2.5
    assert d["s"][:3] == [None, "s1", "s2"]


def test_frame_stage_sizes_dict_and_borrowed_str_columns():
    # the MIZL stage's size pass: a dict column prices codes + levels +
    # bytes; a re-sent region frame's borrowed str column prices its span
    h, p = same_pair()
    try:
        f = pymizu.Frame.from_arrow(
            pa.table(
                {
                    "d": pa.array(
                        [f"v{k % 50}" for k in range(20000)],
                        type=pa.dictionary(pa.int32(), pa.string()),
                    )
                }
            )
        )
        assert h.send(f) is None
        assert p.recv(10).to_dict()["d"][:2] == ["v0", "v1"]
        f = pymizu.Frame.from_arrow(
            pa.table({"s": pa.array([f"s{k % 100}" for k in range(20000)])})
        )
        assert h.send(f) is None
        g = p.recv(10)
        assert p.send(g) is None  # the region-backed frame re-stages
        assert h.recv(10).to_dict()["s"][:2] == ["s0", "s1"]
    finally:
        p.destroy()
        h.destroy()


def test_from_arrow_needs_one_argument():
    with pytest.raises(TypeError, match="exactly one argument"):
        pymizu.Frame.from_arrow()
    f = pymizu.Frame.from_arrow(pa.table({"i": pa.array([1])}))
    with pytest.raises(TypeError):
        f.__arrow_c_stream__(None, None)


def test_frame_export_stream_capsule_freed_unreleased():
    # the capsule destructor releases a stream no consumer released
    f = pymizu.Frame.from_arrow(pa.table({"i": pa.array([1, 2])}))
    cap = f.__arrow_c_stream__()
    del cap
    gc.collect()


FRAME_PEER = """
from pymizu import _pymizu
f = _pymizu._frame_rebuild(["i"], [("i", list(range(20000)))], None)
ch.send(f)
ch.recv()  # stay alive until the test's kill lands
"""


@pytest.mark.skipif(
    os.name == "nt",
    reason="no unlink on Windows: the name resolves while a handle lives",
)
def test_frame_export_after_producer_death():
    # the export's own fresh open of the region fails once a dead
    # producer's verdict unlinked the name — a clean MizuError, the
    # frame itself still readable off its surviving mapping
    ch = pymizu.Channel.create(FRAME_PEER)
    f = ch.recv(30)
    assert type(f).__name__ == "Frame"
    kill_and_reap(ch)
    assert f.to_dict()["i"][3] == 3
    with pytest.raises(pymizu.MizuError):
        f.__arrow_c_stream__()


def test_frame_repr():
    f = pymizu.Frame.from_arrow(pa.table({"i": pa.array([1, 2, 3])}))
    assert repr(f) == "pymizu.Frame(3 rows x 1 cols)"


def test_frame_rejects_mutation_without_invalidating_caches():
    f = pymizu.Frame.from_arrow(pa.table({"i": pa.array([1, 2, 3])}))
    attrs = f._r_attrs
    debug = _pymizu._frame_debug(f)

    name = "extra"
    with pytest.raises(AttributeError):
        setattr(f, name, 1)
    with pytest.raises(AttributeError):
        delattr(f, name)
    with pytest.raises(TypeError):
        operator.setitem(f, 0, 4)
    with pytest.raises(TypeError):
        operator.delitem(f, 0)
    for name in ("names", "row_names", "_r_attrs"):
        with pytest.raises(AttributeError):
            setattr(f, name, None)
        with pytest.raises(AttributeError):
            delattr(f, name)

    assert f.names == ("i",)
    assert f.row_names is None
    assert f._r_attrs is attrs
    assert f.to_dict()["i"].tolist() == [1, 2, 3]
    assert _pymizu._frame_debug(f) == debug


def test_frame_export_stream_schema_served_once():
    # the stream contract: a second get_schema fails and get_last_error
    # names it (a consumer re-request never happens through pyarrow)
    import ctypes

    f = pymizu.Frame.from_arrow(pa.table({"i": pa.array([1, 2])}))
    cap = f.__arrow_c_stream__()
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.restype = ctypes.c_void_p
    get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    addr = get_ptr(cap, b"arrow_array_stream")
    stream = _ArrowArrayStream.from_address(addr)
    schema = _ArrowSchema()
    try:
        assert stream.get_schema(addr, ctypes.byref(schema)) == 0
        for i in range(schema.n_children):  # each child holds a ref
            child = schema.children[i]
            child.contents.release(child)
        schema.release(ctypes.byref(schema))
        assert stream.get_schema(addr, ctypes.byref(schema)) != 0
        assert ctypes.string_at(stream.get_last_error(addr)) == (
            b"the schema was already served"
        )
    finally:
        stream.release(addr)


def test_frame_type_not_constructible():
    with pytest.raises(TypeError, match="cannot create"):
        pymizu.Frame()


def test_frame_debug_type_error():
    with pytest.raises(TypeError, match="needs a Frame"):
        _pymizu._frame_debug(42)


def test_from_arrow_invalid_utf8_names():
    # the name store is bytes until a decode: an invalid-UTF8 column name
    # surfaces at the names property, never silently mangled
    prod = RawArrowStream([("i", b"\xffname", [([1, 2, 3], None)])])
    f = pymizu.Frame.from_arrow(prod)
    with pytest.raises(UnicodeDecodeError):
        _ = f.names


def test_from_arrow_invalid_utf8_string_bytes():
    # an adopted string column's bytes are trusted until the read: an
    # invalid-UTF8 element fails the list and pickle forms' decode
    prod = RawArrowStream([("u", "s", [(([0, 2, 3], b"a\xffb"), None)])])
    f = pymizu.Frame.from_arrow(prod)
    with pytest.raises(UnicodeDecodeError):
        f.to_dict()
    with pytest.raises(UnicodeDecodeError):
        pickle.dumps(f)


def test_from_arrow_invalid_utf8_dict_levels():
    # an adopted dictionary's levels are trusted until the read: an
    # invalid-UTF8 level fails the list and pickle forms' decode
    levels = pa.Array.from_buffers(
        pa.string(),
        2,
        [
            None,
            pa.py_buffer(np.array([0, 1, 2], "int32").tobytes()),
            pa.py_buffer(b"a\xff"),
        ],
    )
    d = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, 1], type=pa.int32()), levels
    )
    f = pymizu.Frame.from_arrow(pa.table({"d": d}))
    with pytest.raises(UnicodeDecodeError):
        f.to_dict()
    with pytest.raises(UnicodeDecodeError):
        pickle.dumps(f)
