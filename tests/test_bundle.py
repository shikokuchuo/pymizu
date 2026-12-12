import datetime
import pickle

import numpy as np
import pytest
from tests.helpers import (
    CarryArray,
    ExitOnUnpickleBuffer,
    FailOnUnpickleBuffer,
    ReduceOnce,
    SnapshotBox,
    array_and_data_len,
    chan_pair,
    make_nd_array,
)

import pymizu
from pymizu import _pymizu


def _channel_pair(slot_size):
    h = _pymizu._channel_new(64, slot_size, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(h.token)
    p.ready_set()
    assert h.ready_wait(5)
    return pymizu.Channel._wrap(h), pymizu.Channel._wrap(p)


def _roundtrip(value, slot_size=256):
    host, peer = _channel_pair(slot_size)
    try:
        host.send(value)
        return peer.recv(timeout=10)
    finally:
        host.destroy()
        peer.destroy()


def _pack(stream, spans):
    return (
        bytes([_pymizu.MIZU_PYMIZU_BUNDLE_MAGIC, 0])
        + len(stream).to_bytes(8, "little")
        + stream
        + len(spans).to_bytes(8, "little")
        + b"".join(len(span).to_bytes(8, "little") for span in spans)
        + b"".join(spans)
    )


def _bundle(value):
    exports = []
    stream = pickle.dumps(value, protocol=5, buffer_callback=exports.append)
    spans = [bytes(buf.raw()) for buf in exports]
    return stream, spans, _pack(stream, spans)


def test_channel_no_export_protocol5():
    host, peer = chan_pair()
    value = datetime.datetime(2026, 12, 12, 8, 30)
    try:
        host.send(value)
        assert peer.recv(timeout=5) == value
    finally:
        host.destroy()
        peer.destroy()


def test_channel_inline_bundle():
    host, peer = _channel_pair(4096)
    value = np.arange(256, dtype=np.float64).reshape(16, 16)
    try:
        host.send(value)
        out = peer.recv(timeout=5)
        np.testing.assert_array_equal(out, value)
        assert out.flags.writeable
    finally:
        host.destroy()
        peer.destroy()


def test_channel_spilled_bundle():
    host, peer = chan_pair()
    value = np.arange(120000, dtype=np.float64).reshape(300, 400)
    try:
        host.send(value)
        out = peer.recv(timeout=5)
        np.testing.assert_array_equal(out, value)
        assert out.flags.writeable
    finally:
        host.destroy()
        peer.destroy()


def test_small_buffer_stays_in_band():
    host, peer = chan_pair()
    value = [pickle.PickleBuffer(bytearray(b"small"))]
    try:
        host.send(value)
        out = peer.recv(timeout=5)
        assert bytes(out[0]) == b"small"
    finally:
        host.destroy()
        peer.destroy()


def test_raw_buffer_error_stays_in_band():
    host, peer = chan_pair()
    value = np.arange(256, dtype=np.float64).reshape(16, 16).copy(order="F")
    try:
        host.send(value)
        out = peer.recv(timeout=5)
        np.testing.assert_array_equal(out, value)
        assert out.flags.writeable
    finally:
        host.destroy()
        peer.destroy()


def test_stateful_reducer_runs_once():
    host, peer = chan_pair()
    ReduceOnce.reduce_calls = 0
    value = ReduceOnce(bytes(range(256)) * 8)
    try:
        host.send(value)
        out = peer.recv(timeout=5)
        assert out.data == value.data
        assert ReduceOnce.reduce_calls == 1
    finally:
        host.destroy()
        peer.destroy()


def test_worker_result_bundle():
    with pymizu.Pool.create(1) as pool:
        out = pool.submit(make_nd_array).collect(timeout=10)
        np.testing.assert_array_equal(out, make_nd_array())
        assert out.flags.writeable


def test_rejected_task_frame_uses_one_dump():
    ReduceOnce.reduce_calls = 0
    a = np.arange(_pymizu.MIZU_ZC_FLOOR + 1, dtype=np.float64)
    box = ReduceOnce(bytes(range(256)) * 8)
    with pymizu.Pool.create(1) as pool:
        out = pool.submit(array_and_data_len, a, box).collect(timeout=10)
        assert out == float(a.sum() + len(box.data))
        assert ReduceOnce.reduce_calls == 1


def test_buffers_are_writable_and_independent():
    first = bytearray(b"a" * 2048)
    second = bytearray(b"b" * 3072)
    value = [pickle.PickleBuffer(first), pickle.PickleBuffer(second)]
    _, _, wire = _bundle(value)
    out = _pymizu._read_stream(wire)
    assert out == [first, second]
    assert all(type(buf) is bytearray for buf in out)
    assert out[0] is not out[1]
    out[0][0] = ord("c")
    assert first[0] == ord("a")
    assert out[1][0] == ord("b")


def test_malformed_bundles():
    _, _, wire = _bundle([pickle.PickleBuffer(bytearray(b"x" * 2048))])
    stream_n = int.from_bytes(wire[2:10], "little")
    nbuf_at = 10 + stream_n
    length_at = nbuf_at + 8
    bad_form = bytearray(wire)
    bad_form[1] = 1
    bad_stream_len = bytearray(wire)
    bad_stream_len[2:10] = len(wire).to_bytes(8, "little")
    huge_stream_len = bytearray(wire)
    huge_stream_len[2:10] = (2**64 - 1).to_bytes(8, "little")
    zero_buffers = bytearray(wire)
    zero_buffers[nbuf_at:length_at] = bytes(8)
    huge_count = bytearray(wire)
    huge_count[nbuf_at:length_at] = (2**64 - 1).to_bytes(8, "little")
    bad_length = bytearray(wire)
    bad_length[length_at : length_at + 8] = (2049).to_bytes(8, "little")
    huge_length = bytearray(wire)
    huge_length[length_at : length_at + 8] = (2**64 - 1).to_bytes(8, "little")
    cases = [
        wire[:1],
        wire[:17],
        wire[:-1],
        bytes(bad_form),
        bytes(bad_stream_len),
        bytes(huge_stream_len),
        bytes(zero_buffers),
        bytes(huge_count),
        bytes(bad_length),
        bytes(huge_length),
        wire + b"tail",
    ]
    for case in cases:
        with pytest.raises(pymizu.MizuError, match="corrupt payload slot"):
            _pymizu._read_stream(case)


def test_buffer_underflow_and_excess():
    value = [
        pickle.PickleBuffer(bytearray(b"a" * 2048)),
        pickle.PickleBuffer(bytearray(b"b" * 2048)),
    ]
    stream, spans, _ = _bundle(value)
    with pytest.raises(pymizu.MizuError, match="corrupt payload slot"):
        _pymizu._read_stream(_pack(stream, spans[:1]))

    stream, spans, _ = _bundle(value[:1])
    with pytest.raises(pymizu.MizuError, match="corrupt payload slot"):
        _pymizu._read_stream(_pack(stream, spans * 2))


def test_user_unpickle_exception_is_unchanged():
    _, _, wire = _bundle(FailOnUnpickleBuffer())
    with pytest.raises(ValueError, match="test unpickle failure"):
        _pymizu._read_stream(wire)


@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.int8,
        np.uint64,
        np.float32,
        np.complex64,
        "datetime64[us]",
        "timedelta64[ns]",
        "S3",
        "U3",
        object,
    ],
)
def test_ndarray_dtype_round_trips(dtype):
    value = np.arange(4096).astype(dtype).reshape(64, 64)
    out = _roundtrip(value)
    np.testing.assert_array_equal(out, value)
    assert out.dtype == value.dtype
    assert out.flags.writeable


def test_structured_ndarray_round_trip():
    value = np.zeros((64, 64), dtype=[("x", "f8"), ("y", "i4")])
    value["x"] = np.arange(4096).reshape(64, 64)
    value["y"] = 7
    out = _roundtrip(value)
    np.testing.assert_array_equal(out, value)
    assert out.dtype == value.dtype
    assert out.flags.writeable


@pytest.mark.parametrize("shape", [(0, 5), (5, 0, 2)])
def test_zero_length_axes(shape):
    value = np.empty(shape, dtype=np.float32)
    out = _roundtrip(value)
    np.testing.assert_array_equal(out, value)
    assert out.flags.writeable


def test_aliased_exports_become_independent_buffers():
    value = np.arange(4096, dtype=np.float64).reshape(64, 64)
    out = _roundtrip([value, value.view()])
    np.testing.assert_array_equal(out[0], value)
    np.testing.assert_array_equal(out[1], value)
    assert not np.shares_memory(out[0], out[1])
    out[0][0, 0] = -1
    assert out[1][0, 0] == 0
    assert value[0, 0] == 0


def test_strided_array_stays_in_band():
    value = np.arange(4096, dtype=np.float64).reshape(64, 64)[::2, ::2]
    out = _roundtrip(value)
    np.testing.assert_array_equal(out, value)
    assert out.flags.writeable


def test_ndarray_subclass_preserves_state():
    value = CarryArray(
        np.arange(4096, dtype=np.float64).reshape(64, 64), "kept"
    )
    out = _roundtrip(value)
    assert type(out) is CarryArray
    assert out.tag == "kept"
    np.testing.assert_array_equal(out, value)


def test_dataframe_round_trip_is_writable():
    pd = pytest.importorskip("pandas")
    value = pd.DataFrame({f"c{i}": np.arange(1000) * i for i in range(4)})
    out = _roundtrip(value)
    pd.testing.assert_frame_equal(out, value)
    out.iloc[0, 0] = -1
    assert value.iloc[0, 0] == 0


def test_arrow_table_round_trip():
    pa = pytest.importorskip("pyarrow")
    value = pa.table({"x": np.arange(4096), "s": ["a", "b"] * 2048})
    out = _roundtrip(value)
    assert out.equals(value)


def test_oversized_pickle_stream_and_exports_spill():
    value = {
        "array": np.arange(256, dtype=np.float64).reshape(16, 16),
        "text": "x" * 70000,
    }
    out = _roundtrip(value, slot_size=4096)
    np.testing.assert_array_equal(out["array"], value["array"])
    assert out["text"] == value["text"]


def test_export_snapshot_is_taken_after_dump():
    value = SnapshotBox(bytearray([1]) + bytearray(2047), "early")
    out = _roundtrip(value)
    assert value.data[0] == 99
    assert out.data[0] == 99
    assert out.label == "late"


def test_user_base_exception_is_unchanged():
    _, _, wire = _bundle(ExitOnUnpickleBuffer())
    with pytest.raises(SystemExit):
        _pymizu._read_stream(wire)


def test_trailing_pickle_stream_bytes_follow_stock_loads():
    stream, spans, _ = _bundle([pickle.PickleBuffer(bytearray(b"x" * 2048))])
    stream += b"ignored"
    out = _pymizu._read_stream(_pack(stream, spans))
    assert out == [bytearray(b"x" * 2048)]
