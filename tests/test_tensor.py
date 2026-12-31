"""Dense tensors (MIZT): the region and stream carriers, by-reference
relay, the numpy home, the task-frame leaves and their shared region, the
``_TensorView`` exports, and the wrap policy."""

import array
import ctypes
import functools
import gc
import os
import pathlib
import pickle
import subprocess
import sys
import textwrap
import threading

import pytest
from tests.helpers import (
    CAPS_R,
    CHURN_FALLBACK,
    CarryArray,
    add_one_in_place,
    backward_frees,
    chan_pair,
    dump_count,
    foreign_pair,
    identity,
    mizt_layout,
    tensor_drop,
    tensor_keep,
    tensor_refs,
    tensor_report,
    torch_arange,
    torch_dict,
    torch_in_modules,
    wait_until,
)

import pymizu
from pymizu import _pymizu
from pymizu._pymizu import (
    _channel_send_raw,
    _pickle_dump_count,
    _read_stream,
    _region_zc,
    _task_frame,
    _tensor_classify,
    _tensor_live,
    _tensor_ref,
    _tensor_view,
    _write_stream,
)

np = pytest.importorskip("numpy", reason="numpy not installed")
try:
    import torch
except ImportError:
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed")

FLOOR = _pymizu.MIZU_ZC_FLOOR
CAPS_T = CAPS_R | _pymizu.MIZU_CAP_MIZT
REFHELD = _pymizu.MIZU_ZC_FLAG_REFHELD
DTYPES = [
    "float16",
    "float32",
    "float64",
    "bfloat16",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bool",
    "complex64",
    "complex128",
]


@pytest.fixture
def pair():
    h, p = chan_pair()
    yield h, p
    h.destroy()
    p.destroy()


@pytest.fixture(scope="module")
def pool():
    p = pymizu.Pool.create(2)
    yield p
    p.stop()


@pytest.fixture(scope="module")
def single():
    p = pymizu.Pool.create(1)
    yield p
    p.stop()


def _send(pair, x):
    h, p = pair
    assert h.send(x) is None
    return p.recv(timeout=10)


def _past(dtype):
    return FLOOR // np.dtype(dtype).itemsize + 1


def _zc(ident):
    return _region_zc(ident.split("[")[0])


def _reap(sender, receiver):
    """One more message: the sender's stage releases what the receiver has
    consumed."""
    assert sender.send(None) is None
    assert receiver.recv(timeout=10) is None


def _layout(x):
    """A tensor's MIZT layout bytes off the 'I' writer."""
    stream = _write_stream(x)
    assert stream[:3] == bytes([_pymizu.MIZU_INTEROP_MAGIC, 1, 0x14])
    return stream[3:]


class _Producer:
    def __init__(self, array, hook=None):
        self._array = array
        self._hook = hook

    def __dlpack__(self, **kwargs):
        if self._hook is not None:
            self._hook()
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


# --- the two carriers --------------------------------------------------------


@pytest.mark.parametrize("name", DTYPES)
@pytest.mark.parametrize("region", [False, True])
@needs_torch
def test_torch_dtype_round_trips(pair, name, region):
    dtype = getattr(torch, name)
    n = FLOOR + 1 if region else 6
    x = (torch.arange(n) % 2).to(dtype)
    before = _pickle_dump_count()
    out = _send(pair, x)
    assert _pickle_dump_count() == before
    assert type(out) is torch.Tensor
    assert out.dtype == dtype
    assert torch.equal(out, x)
    assert (_tensor_ref(out) is not None) == region


def _unsupported_dtypes():
    names = ["complex32", "float8_e4m3fn", "float8_e5m2"]
    return [n for n in names if torch is not None and hasattr(torch, n)]


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
@pytest.mark.parametrize("name", _unsupported_dtypes())
@needs_torch
def test_dtype_outside_the_table_keeps_pickle(pair, name):
    x = torch.zeros(4, dtype=getattr(torch, name))
    before = _pickle_dump_count()
    assert pair[0].send(x) is None
    assert _pickle_dump_count() == before + 1
    try:
        out = pair[1].recv(timeout=10)
    except AttributeError:
        pass  # torch's own unpickle rejects some of these dtypes
    else:
        assert out.dtype == x.dtype
    with pytest.raises(pymizu.DeclinedError, match="dtype or shape"):
        _write_stream(x)
    fh, fp = foreign_pair(CAPS_T)
    try:
        with pytest.raises(pymizu.DeclinedError, match="dtype or shape"):
            fh.send(x)
    finally:
        fh.destroy()
        fp.destroy()


def _shapes():
    t = torch.arange(24, dtype=torch.int32).reshape(4, 6)
    return {
        "scalar": (torch.tensor(3.5), []),
        "empty": (torch.zeros(0, 3), [3, 1]),
        "contiguous": (t, [6, 1]),
        "permuted": (t.T, [1, 6]),
        "broadcast": (t.expand(2, 4, 6), [0, 6, 1]),
        "step": (t[::2], [6, 1]),
        "inner": (t[:, :3], [3, 1]),
        "offset": (t[2:], [6, 1]),
    }


SHAPES = [
    "scalar",
    "empty",
    "contiguous",
    "permuted",
    "broadcast",
    "step",
    "inner",
    "offset",
]


@pytest.mark.parametrize("case", SHAPES)
@needs_torch
def test_shapes_and_the_compaction_bound(pair, case):
    x, strides = _shapes()[case]
    out = _send(pair, x)
    assert out.shape == x.shape
    assert torch.equal(out, x)
    assert list(out.stride()) == strides
    view = _tensor_view(_layout(x))
    assert list(view.shape) == list(x.shape)
    assert list(view.strides) == strides
    # a span past the dense bytes is gathered: the wire never exceeds
    # numel * itemsize
    data = len(_layout(x)) - (64 + (-(-16 * x.dim() // 64)) * 64)
    assert data <= x.numel() * x.element_size()


@needs_torch
def test_region_is_writable_and_shared(pair):
    h, p = pair
    x = torch.arange(_past("float32"), dtype=torch.float32)
    out = _send(pair, x)
    ident = _tensor_ref(out)
    assert ident is not None and "[" not in ident
    out[0] = 42.0
    assert x[0] == 0.0
    p.send(out)
    back = h.recv(timeout=10)
    assert back[0] == 42.0
    back.add_(1)
    assert out[0] == 43.0


# --- by-reference relay ------------------------------------------------------


@needs_torch
def test_torch_relay_moves_no_bytes(pair):
    h, p = pair
    x = torch.arange(_past("float32"), dtype=torch.float32)
    out = _send(pair, x)
    ident = _tensor_ref(out)
    _reap(h, p)
    assert _zc(ident) == (1, 0)
    assert p.send(out) is None
    back = h.recv(timeout=10)
    assert _tensor_ref(back) == ident
    assert _zc(ident) == (2, REFHELD)
    assert torch.equal(back, x)


@needs_torch
def test_relay_needs_the_exact_geometry(pair):
    out = _send(pair, torch.arange(_past("float32"), dtype=torch.float32))
    assert _tensor_ref(out) is not None
    assert _tensor_ref(out[1:]) is None
    assert _tensor_ref(out[::2]) is None
    assert _tensor_ref(out.reshape(-1, 1)) is None
    assert _tensor_ref(out.view(torch.int32)) is None
    assert _tensor_ref(out.view_as(out)) == _tensor_ref(out)


@pytest.mark.parametrize(
    "home", [pytest.param("torch", marks=needs_torch), "numpy", "view"]
)
def test_relay_outlives_its_dropped_sender(pair, home):
    h, p = pair
    n = _past("float32")
    if home == "torch":
        x = torch.arange(n, dtype=torch.float32)
        want = x.numpy().copy()
    else:
        x = np.arange(2 * n, dtype=np.float32).reshape(2, n)
        want = x.copy()
    out = _send(pair, x)
    ident = _tensor_ref(out)
    assert ident is not None
    _reap(h, p)
    obj = out.base.obj if home == "view" else out
    assert p.send(obj) is None
    del obj, out
    gc.collect()
    # only the stage's pin holds the region now
    assert _zc(ident) == (1, REFHELD)
    back = h.recv(timeout=10)
    assert _tensor_ref(back) == ident
    assert np.array_equal(np.asarray(back), want)
    _reap(p, h)
    assert _zc(ident)[0] == 1
    del back
    gc.collect()
    assert _zc(ident)[0] == 0


@needs_torch
@pytest.mark.parametrize("n", [16, _past("float32")])
def test_relay_arrives_as_the_type_sent(pair, n):
    h, p = pair
    a = _send(pair, torch.ones(2, n)).numpy()
    ident = _tensor_ref(a)
    p.send(a)
    arrived = h.recv(timeout=10)
    assert type(arrived) is np.ndarray and _tensor_ref(arrived) == ident
    # the override travels on through a bare view
    h.send(arrived.base.obj)
    assert type(p.recv(timeout=10)) is np.ndarray
    t = torch.from_numpy(_send(pair, np.ones((2, n), dtype=np.float32)))
    ident = _tensor_ref(t)
    p.send(t)
    arrived = h.recv(timeout=10)
    assert type(arrived) is torch.Tensor and _tensor_ref(arrived) == ident


@needs_torch
def test_memoryview_relay_keeps_the_region_home(pair):
    h, p = pair
    out = _send(pair, torch.ones(2, _past("float32")))
    p.send(memoryview(out.numpy()))
    back = h.recv(timeout=10)
    assert type(back) is torch.Tensor and _tensor_ref(back) == _tensor_ref(out)


@needs_torch
@pytest.mark.parametrize("n", [16, _past("float32")])
def test_task_relays_arrive_as_the_type_sent(pool, n):
    # a list-layout leaf past the gate, the frame's own bytes below it
    t = pool.submit(identity, torch.ones(2, n)).collect(timeout=30)
    a = pool.submit(identity, np.ones((2, n), dtype=np.float32)).collect(
        timeout=30
    )
    assert type(t) is torch.Tensor and type(a) is np.ndarray
    for x in (t.numpy(), torch.from_numpy(a)):
        rows = pool.submit(tensor_report, x, k=x).collect(timeout=30)
        assert [row[0] for row in rows] == [type(x).__name__] * 2
        assert type(pool.submit(identity, x).collect(timeout=30)) is type(x)


def test_reference_home_is_checked(pair):
    h, p = pair
    out = _send(pair, np.ones((2, _past("float32")), dtype=np.float32))
    ident = _tensor_ref(out)
    frame = _pymizu._frame_rebuild(["g"], [("g", [0.5] * FLOOR)], None)
    assert h.send(frame) is None
    got = p.recv(timeout=10)
    name = _pymizu._frame_debug(got)["region"][0]
    _reap(h, p)
    count = _zc(ident), _zc(name)
    for target, aux in ((ident, 3), (ident, 255), (name, 2)):
        _channel_send_raw(h._h, (target, aux))
        with pytest.raises(pymizu.MizuError, match="corrupt payload slot"):
            p.recv(timeout=10)
    assert (_zc(ident), _zc(name)) == count
    # the bits above the home byte are ignored
    _channel_send_raw(h._h, (ident, 0x100))
    assert type(p.recv(timeout=10)) is np.ndarray


@needs_torch
def test_two_wraps_share_one_mapping(pair):
    h, p = pair
    out = _send(pair, torch.arange(_past("float64"), dtype=torch.float64))
    ident = _tensor_ref(out)
    live = _tensor_live()
    p.send(out)
    back = h.recv(timeout=10)
    h.send(back)
    again = p.recv(timeout=10)
    # the REF read hit the mapping the SHM_VEC read cached
    assert again.data_ptr() == out.data_ptr()
    assert _tensor_live() == live + 2
    again[3] = -1.0
    assert out[3] == -1.0
    del out
    gc.collect()
    assert _tensor_ref(again) == ident
    assert again[3] == -1.0
    del again, back
    gc.collect()


def test_recycled_vector_region_becomes_a_writable_tensor(pair):
    h, p = pair
    n = 4 * FLOOR
    frame = _pymizu._frame_rebuild(["g"], [("g", [0.5] * (n // 8))], None)
    assert h.send(frame) is None
    got = p.recv(timeout=10)
    name = _pymizu._frame_debug(got)["region"][0]
    del got
    gc.collect()
    _reap(h, p)
    # the tensor lands in the freed region: the reader's cached mapping
    # still has the vector layout's read-only tail
    x = np.arange(n // 4 - 64, dtype=np.float32).reshape(2, -1)
    out = _send(pair, x)
    assert _tensor_ref(out) == name
    out += 1
    assert np.array_equal(out, x + 1)


def test_many_held_views(pair):
    xs = [
        np.full((2, _past("float32")), float(i), dtype=np.float32)
        for i in range(_pymizu.MIZU_OPEN_CACHE_MAX + 4)
    ]
    outs = [_send(pair, x) for x in xs]
    for x, out in zip(xs, outs, strict=True):
        assert np.array_equal(out, x)
        if not CHURN_FALLBACK:
            assert _tensor_ref(out) is not None


# --- the numpy home ----------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda n: np.arange(2 * n, dtype=np.float64).reshape(2, n),
        lambda n: np.arange(n, dtype=np.float32),
        lambda n: np.arange(n, dtype=np.int16).reshape(n, 1),
        lambda n: (np.arange(n) % 2).astype(bool),
        lambda n: np.arange(n).astype(np.complex64),
        lambda n: np.arange(n, dtype=np.uint64).reshape(1, 1, n),
    ],
    ids=[
        "float64-2d",
        "float32",
        "int16-2d",
        "bool",
        "complex64",
        "uint64-3d",
    ],
)
@pytest.mark.parametrize("region", [False, True])
def test_numpy_home_returns_an_array(pair, make, region):
    a = make(FLOOR + 1 if region else 6)
    before = _pickle_dump_count()
    out = _send(pair, a)
    assert _pickle_dump_count() == before
    assert type(out) is np.ndarray
    assert out.dtype == a.dtype and out.shape == a.shape
    assert np.array_equal(out, a)
    assert out.flags.writeable
    view = out.base.obj
    assert type(view) is _pymizu._TensorView
    assert view.home == 2
    assert (view.identifier is not None) == region


def test_numpy_zero_dim_array(pair):
    a = np.array(2.5, dtype=np.float32)
    out = _send(pair, a)
    assert type(out) is np.ndarray and out.shape == () and out == a


def test_raw_tier_keeps_its_arrays(pair):
    a = np.arange(_past("float64"), dtype=np.float64)
    out = _send(pair, a)
    assert np.array_equal(out, a)
    assert _tensor_ref(out) is None
    assert type(getattr(out.base, "obj", None)) is not _pymizu._TensorView


@pytest.mark.parametrize(
    "make",
    [
        lambda: CarryArray(np.arange(12, dtype=np.float32).reshape(3, 4)),
        lambda: np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::2],
        lambda: np.array(["2026-12-29"], dtype="datetime64[D]").reshape(1, 1),
        lambda: np.zeros((2, 2), dtype=[("a", "i4"), ("b", "f8")]),
        lambda: np.arange(4, dtype=">f4").reshape(2, 2),
    ],
    ids=["subclass", "strided", "datetime", "structured", "big-endian"],
)
def test_other_arrays_keep_the_bundle(pair, make):
    a = make()
    before = _pickle_dump_count()
    out = _send(pair, a)
    assert _pickle_dump_count() == before + 1
    assert type(out) is type(a)
    assert out.dtype == a.dtype
    assert np.array_equal(out, a)


def test_numpy_home_relays_by_reference(pair):
    h, p = pair
    n = _past("float32")
    a = np.arange(3 * n, dtype=np.float32).reshape(3, n)
    out = _send(pair, a)
    ident = _tensor_ref(out)
    assert ident is not None
    assert _tensor_ref(out[1:]) is None
    p.send(out)
    back = h.recv(timeout=10)
    assert type(back) is np.ndarray
    assert _tensor_ref(back) == ident
    assert np.array_equal(back, a)


def test_subclass_over_a_view_goes_by_value(pair):
    # a mask or a label set rides the object, never the region
    a = _send(pair, np.zeros((2, _past("float32")), dtype=np.float32))
    ident = _tensor_ref(a)
    assert ident is not None
    assert _tensor_ref(memoryview(a)) == ident
    masked = np.ma.masked_array(a, mask=a == 0)
    labeled = a.view(pymizu.DimArray)
    labeled.dimnames = (("x", "y"), None)
    assert _tensor_ref(masked) is None
    assert _tensor_ref(labeled) is None
    out = _send(pair, masked)
    assert type(out) is np.ma.MaskedArray and out.mask.all()
    out = _send(pair, labeled)
    assert type(out) is pymizu.DimArray and _tensor_ref(out) is None


@needs_torch
def test_writes_are_visible_through_every_home(pair):
    n = _past("float32")
    a = _send(pair, np.zeros((2, n), dtype=np.float32))
    view = a.base.obj
    t = torch.from_dlpack(view)
    mv = memoryview(view)
    assert not mv.readonly and mv.format == "f" and mv.shape == (2, n)
    t[0, 0] = 1.0
    a[0, 1] = 2.0
    mv[0, 2] = 3.0
    for home in (t, a, mv):
        assert [float(home[0, i]) for i in range(3)] == [1.0, 2.0, 3.0]


# --- the _TensorView exports -------------------------------------------------


def test_view_dlpack_protocol():
    view = _tensor_view(mizt_layout(0, 32, 1, [6], [1], bytes(24)))
    assert view.__dlpack_device__() == (1, 0)
    assert '"dltensor"' in repr(view.__dlpack__())
    assert '"dltensor"' in repr(view.__dlpack__(max_version=(1, 0)))
    assert '"dltensor"' in repr(view.__dlpack__(dl_device=(1, 0), copy=False))
    for kwargs in (
        {"stream": 1},
        {"copy": True},
        {"read_only": True},
        {"dl_device": (2, 0)},
        {"dl_device": (1, 1)},
    ):
        with pytest.raises(BufferError):
            view.__dlpack__(**kwargs)
    with pytest.raises(TypeError):
        view.__dlpack__(None)
    # numpy's import of a legacy capsule is zero-copy and read-only
    a = np.asarray(view)
    b = np.from_dlpack(view)
    a[0] = 9
    assert b[0] == 9 and not b.flags.writeable


@needs_torch
def test_view_dlpack_export_aliases_and_outlives_the_view():
    view = _tensor_view(_layout(torch.arange(6, dtype=torch.int32)))
    t = torch.from_dlpack(view)
    a = np.asarray(view)
    t[0] = 9
    assert a[0] == 9
    del view, a
    gc.collect()
    assert t.tolist() == [9, 1, 2, 3, 4, 5]


def test_view_properties_and_pickle_refusal():
    data = np.arange(24, dtype=np.float32)
    view = _tensor_view(mizt_layout(2, 32, 1, [6, 4], [1, 6], data.tobytes()))
    assert view.shape == (6, 4) and view.strides == (1, 6)
    assert view.dtype == "float32" and view.home == 1
    assert view.refcount is None and view.flags is None
    assert view.identifier is None
    assert repr(view) == "<_TensorView float32 (6, 4)>"
    assert np.array_equal(np.asarray(view), data.reshape(4, 6).T)
    assert not memoryview(view).c_contiguous
    with pytest.raises(BufferError, match="not contiguous"):
        np.frombuffer(view, dtype=np.float32)
    with pytest.raises(TypeError, match="torch.Tensor or numpy array"):
        pickle.dumps(view)


@needs_torch
def test_bfloat16_has_dlpack_but_no_buffer():
    x = torch.arange(4, dtype=torch.bfloat16)
    view = _tensor_view(_layout(x))
    assert view.dtype == "bfloat16"
    with pytest.raises(BufferError, match="bfloat16"):
        memoryview(view)
    assert torch.equal(torch.from_dlpack(view), x)


@pytest.mark.parametrize("home", [0, 1, 2])
def test_stream_view_resends_by_value_with_its_home(pair, home):
    data = np.arange(6, dtype=np.float32).tobytes()
    view = _tensor_view(mizt_layout(2, 32, home, [2, 3], [3, 1], data))
    assert _tensor_ref(view) is None
    out = _send(pair, view)
    numpy_home = home == 2 or torch is None
    assert type(out) is (np.ndarray if numpy_home else torch.Tensor)
    assert np.asarray(out).tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert _layout(view) == mizt_layout(2, 32, home, [2, 3], [3, 1], data)
    # a strided span re-sends whole, with its strides
    strided = mizt_layout(2, 32, home, [2, 3], [6, 2], bytes(range(44)))
    assert _layout(_tensor_view(strided)) == strided


@needs_torch
def test_bfloat16_view_resends_by_value(pair):
    bf16 = _layout(torch.arange(5, dtype=torch.bfloat16))
    out = _send(pair, _tensor_view(bf16))
    assert out.dtype == torch.bfloat16 and out.tolist() == [0, 1, 2, 3, 4]


def test_region_view_resends_by_reference(pair):
    h, p = pair
    a = _send(pair, np.zeros((2, _past("float64")), dtype=np.float64))
    view = a.base.obj
    assert view.identifier == _tensor_ref(view)
    assert view.refcount >= 1 and view.flags == 0
    p.send(view)
    back = h.recv(timeout=10)
    assert _tensor_ref(back) == view.identifier
    assert view.flags == REFHELD


@pytest.mark.parametrize("region", [False, True])
@pytest.mark.parametrize(
    "stride",
    [
        lambda x: x.transpose(2, 0, 1),
        lambda x: x[:, ::2],
        lambda x: x[1::3, :, ::5],
        lambda x: x[:, 1:2, :],
    ],
    ids=("transposed", "stepped", "stepped-twice", "narrowed"),
)
def test_strided_producer_arrives_with_its_values(stride, region):
    n = 200 if region else 10
    x = stride(np.arange(20 * 6 * n, dtype=np.float32).reshape(20, 6, n))
    fh, fp = foreign_pair(CAPS_T)
    try:
        fh.send(_Producer(x))
        got = fp.recv(timeout=10)
        assert np.array_equal(np.asarray(got), x)
    finally:
        fp.destroy()
        fh.destroy()


def test_tensor_leaf_of_a_nested_list_relays_by_path():
    x = np.arange(2 * _past("float32"), dtype=np.float32).reshape(2, -1)
    fh, fp = foreign_pair(CAPS_T)
    try:
        fh.send(["head", [1, _Producer(x)], _Producer(x + 1)])
        leaf = fp.recv(timeout=10)[1][1]
        ident = _tensor_ref(leaf)
        assert ident.endswith("[2,2]")
        fp.send(leaf)
        back = fh.recv(timeout=10)
        assert _tensor_ref(back) == ident
        assert np.array_equal(np.asarray(back), x)
    finally:
        fp.destroy()
        fh.destroy()


def test_bfloat16_view_exports_only_through_dlpack():
    view = _tensor_view(mizt_layout(4, 16, 2, [4], [1], bytes(8)))
    assert view.dtype == "bfloat16"
    with pytest.raises(BufferError, match="bfloat16"):
        memoryview(view)
    assert '"dltensor"' in repr(view.__dlpack__())


def test_corrupt_layouts_are_rejected():
    good = mizt_layout(2, 32, 1, [2], [1], bytes(8))
    assert _tensor_view(good).shape == (2,)
    for bad in (
        good[:-1],
        good + b"\x00",
        mizt_layout(2, 32, 3, [2], [1], bytes(8)),
        mizt_layout(2, 24, 1, [2], [1], bytes(6)),
        mizt_layout(2, 32, 1, [2], [-1], bytes(8)),
        mizt_layout(2, 32, 1, [2], [1], bytes(4)),
    ):
        with pytest.raises(pymizu.MizuError, match="corrupt"):
            _tensor_view(bad)
    stream = bytes([_pymizu.MIZU_INTEROP_MAGIC, 1, 0x14]) + good
    assert _read_stream(stream).tolist() == [0.0, 0.0]
    with pytest.raises(pymizu.MizuError):
        _read_stream(stream[:-1])


@pytest.mark.parametrize(
    ("code", "bits", "dtype"),
    [
        (0, 8, "int8"),
        (0, 16, "int16"),
        (0, 32, "int32"),
        (0, 64, "int64"),
        (1, 8, "uint8"),
        (1, 16, "uint16"),
        (1, 32, "uint32"),
        (1, 64, "uint64"),
        (2, 16, "float16"),
        (2, 32, "float32"),
        (2, 64, "float64"),
        (5, 64, "complex64"),
        (5, 128, "complex128"),
        (6, 8, "bool"),
    ],
)
def test_tensor_view_exports_its_dtype(code, bits, dtype):
    want = np.array([1, 0, 1], dtype=dtype)
    view = _tensor_view(mizt_layout(code, bits, 2, [3], [1], want.tobytes()))
    assert view.dtype == dtype
    got = np.asarray(view)
    assert got.dtype == want.dtype
    assert np.array_equal(got, want)


def test_tensor_view_refuses_a_fortran_buffer():
    data = np.arange(6, dtype=np.float32)
    view = _tensor_view(mizt_layout(2, 32, 2, [2, 3], [3, 1], data.tobytes()))
    get_buffer = ctypes.pythonapi.PyObject_GetBuffer
    get_buffer.argtypes = [ctypes.py_object, ctypes.c_void_p, ctypes.c_int]
    buf = ctypes.create_string_buffer(256)
    strides, f_contiguous = 0x18, 0x40
    with pytest.raises(BufferError, match="Fortran"):
        get_buffer(view, buf, strides | f_contiguous)
    assert np.array_equal(np.asarray(view), data.reshape(2, 3))


# --- what does not export ----------------------------------------------------


@needs_torch
def test_requires_grad_keeps_pickle(pair):
    x = torch.ones(4, requires_grad=True)
    before = _pickle_dump_count()
    out = _send(pair, x)
    assert _pickle_dump_count() == before + 1
    assert out.requires_grad and torch.equal(out, x)


@needs_torch
def test_inference_tensor_arrives_ordinary(pair):
    with torch.inference_mode():
        x = torch.ones(4)
    assert x.is_inference()
    before = _pickle_dump_count()
    out = _send(pair, x)
    assert _pickle_dump_count() == before
    assert not out.is_inference() and torch.equal(out, x)


if torch is not None:

    class _SubTensor(torch.Tensor):
        pass


@pytest.mark.parametrize(
    "make",
    [
        lambda: torch.nn.Parameter(torch.ones(3)),
        lambda: torch.ones(3).as_subclass(_SubTensor),
    ],
    ids=["parameter", "subclass"],
)
@needs_torch
def test_tensor_subclass_keeps_its_type(pair, make):
    x = make()
    before = _pickle_dump_count()
    out = _send(pair, x)
    assert _pickle_dump_count() == before + 1
    assert type(out) is type(x)


def _device():
    if torch is None:
        return None
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


@pytest.mark.skipif(_device() is None, reason="no non-CPU torch device")
def test_device_tensor_declines(pair):
    x = torch.ones(4, device=_device())
    before = _pickle_dump_count()
    out = _send(pair, x)
    assert _pickle_dump_count() == before + 1
    assert out.device.type == x.device.type
    fh, fp = foreign_pair(CAPS_T)
    try:
        with pytest.raises(pymizu.DeclinedError, match=r"\.cpu\(\)"):
            fh.send(x)
    finally:
        fh.destroy()
        fp.destroy()


def test_arrow_producer_keeps_its_arrow_form(pair):
    pa = pytest.importorskip("pyarrow")
    arr = pa.array([1.0, None, 3.0])
    assert hasattr(arr, "__dlpack__")
    out = _send(pair, arr)
    assert out.equals(arr)
    fh, fp = foreign_pair(CAPS_T)
    try:
        fh.send(arr)
        got = fp.recv(timeout=10)
        assert type(got) is np.ndarray and np.isnan(got[1])
        # nested, an Arrow array stays declined: never a tensor
        with pytest.raises(pymizu.DeclinedError, match="no portable home"):
            fh.send([pa.array([1.0, 2.0])])
    finally:
        fh.destroy()
        fp.destroy()


# --- the classifier ----------------------------------------------------------

VIEW, TORCH, DLPACK, BUFFER = 1, 2, 4, 8
NONE = ("none", None)


class _ArrowProducer(_Producer):
    def __arrow_c_array__(self, requested_schema=None):
        raise NotImplementedError


def _verdicts(x):
    return [_tensor_classify(x, a) for a in (VIEW, TORCH, DLPACK, BUFFER)]


def test_classify_views_arrays_and_producers(pair):
    owned = _tensor_view(mizt_layout(2, 32, 2, [2], [1], bytes(8)))
    # a view exports a buffer, so it is no DLPack producer
    assert _verdicts(owned) == [("value", 2), NONE, NONE, NONE]

    a = np.ones((2, _past("float32")), dtype=np.float32)
    live = _send(pair, a)
    ref = ("ref", _tensor_ref(live))
    assert ref[1] is not None
    assert _verdicts(live) == [NONE, NONE, NONE, ref]
    assert _verdicts(memoryview(live)) == [NONE, NONE, NONE, ref]
    for x in (a, memoryview(a), live[1:], live.view(CarryArray), [live], 1):
        assert _verdicts(x) == [NONE] * 4

    assert _verdicts(_Producer(a)) == [NONE, NONE, ("value", 0), NONE]
    assert _verdicts(_ArrowProducer(a)) == [NONE] * 4
    kind, why = _tensor_classify(_Producer(a[:, ::-1]), DLPACK)
    assert kind == "declined" and "negative strides" in why


@needs_torch
def test_classify_torch(pair):
    x = torch.ones(3)
    value = ("value", 1)
    assert _verdicts(x) == [NONE, value, value, NONE]
    live = _send(pair, torch.ones(_past("float32")))
    ref = ("ref", _tensor_ref(live))
    assert _verdicts(live) == [NONE, ref, ref, NONE]
    assert _verdicts(live[1:]) == [NONE, value, value, NONE]
    sub = x.as_subclass(_SubTensor)
    assert _verdicts(sub) == [NONE, NONE, ("value", 0), NONE]
    grad = torch.ones(3, requires_grad=True)
    assert _tensor_classify(grad, VIEW | BUFFER) == NONE
    for accept in (TORCH, DLPACK):
        with pytest.raises(BufferError, match="detach"):
            _tensor_classify(grad, accept)


@pytest.mark.skipif(_device() is None, reason="no non-CPU torch device")
def test_classify_device_tensor():
    kind, why = _tensor_classify(torch.ones(4, device=_device()), TORCH)
    assert kind == "declined" and ".cpu()" in why


# --- the capability gate -----------------------------------------------------


def _python_peer_without_tensors():
    caps = _pymizu.MIZU_PY_CAPS & ~_pymizu.MIZU_CAP_MIZT
    h = _pymizu._channel_new(64, 256, 1 << 20, False, b"")
    p, _ = _pymizu._channel_attach(
        h.token, _ident=(_pymizu.MIZU_LANG_PYTHON, caps)
    )
    p.ready_set()
    assert h.ready_wait(5)
    return h, p


def test_same_language_peer_without_the_bit():
    h, p = _python_peer_without_tensors()
    try:
        values = [np.arange(12, dtype=np.float32).reshape(3, 4)]
        if torch is not None:
            values.append(torch.arange(_past("float32"), dtype=torch.float32))
        for x in values:
            before = _pickle_dump_count()
            assert h.send(x) is None
            out = p.recv(timeout=10)
            assert _pickle_dump_count() == before + 1
            assert type(out) is type(x)
            assert _tensor_ref(out) is None
            assert np.array_equal(np.asarray(out), np.asarray(x))
        view = _tensor_view(mizt_layout(2, 32, 1, [2], [1], bytes(8)))
        with pytest.raises(TypeError, match="torch.Tensor or numpy array"):
            h.send(view)
    finally:
        h.destroy()
        p.destroy()


def test_foreign_peer_without_the_bit_declines():
    fh, fp = foreign_pair(CAPS_R)
    try:
        view = _tensor_view(mizt_layout(2, 32, 1, [2], [1], bytes(8)))
        values = [view, [1, view]]
        if torch is not None:
            values += [torch.ones(3), [1, torch.ones(3)]]
        for x in values:
            with pytest.raises(pymizu.DeclinedError, match="reads tensors"):
                fh.send(x)
        # a buffer keeps its existing by-value path
        a = np.arange(6, dtype=np.float64).reshape(2, 3)
        fh.send(a)
        assert np.array_equal(fp.recv(timeout=10), a)
    finally:
        fh.destroy()
        fp.destroy()


@needs_torch
def test_foreign_carriers_and_nested_leaves():
    fh, fp = foreign_pair(CAPS_T)
    try:
        small = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        big = torch.arange(_past("float64"), dtype=torch.float64)
        for x in (small, big, small.T, torch.tensor(1.5)):
            fh.send(x)
            out = fp.recv(timeout=10)
            assert type(out) is torch.Tensor and torch.equal(out, x)
        assert _tensor_ref(out) is None
        fh.send(big)
        assert _tensor_ref(fp.recv(timeout=10)) is not None
        fh.send([small, "x", {"k": big, "v": _tensor_view(_layout(small))}])
        out = fp.recv(timeout=10)
        assert torch.equal(out[0], small) and out[1].to_list() == ["x"]
        assert torch.equal(out[2]["k"], big)
        assert torch.equal(out[2]["v"], small)
        with pytest.raises(BufferError, match="detach"):
            fh.send(torch.ones(3, requires_grad=True))
        with pytest.raises(pymizu.DeclinedError, match=r"detach.* at x\[0\]"):
            fh.send([torch.ones(3, requires_grad=True)])
    finally:
        fh.destroy()
        fp.destroy()


@needs_torch
def test_foreign_container_holds_tensors_in_one_region():
    fh, fp = foreign_pair(CAPS_T)
    try:
        big = torch.arange(2 * _past("float32"), dtype=torch.float32)
        wide = big.reshape(2, -1).t()
        fh.send({"a": big, "b": [wide, torch.tensor(7), "x"]})
        out = fp.recv(timeout=10)
        ia, ib = _tensor_ref(out["a"]), _tensor_ref(out["b"][0])
        assert _frame_names([ia, ib]) == {ia.split("[")[0]}
        assert (ia[-3:], ib[-5:]) == ("[1]", "[2,1]")
        assert torch.equal(out["a"], big)
        assert torch.equal(out["b"][0], wide)
        assert out["b"][1].item() == 7
        # a received tensor in a container goes by value
        fh.send([out["a"], 1])
        again = fp.recv(timeout=10)
        assert _frame_names([_tensor_ref(again[0])]) != {ia.split("[")[0]}
        assert torch.equal(again[0], big)
    finally:
        fh.destroy()
        fp.destroy()


def test_container_changed_by_an_export_is_not_published():
    fh, fp = foreign_pair(CAPS_T)
    try:
        big = np.zeros((2, _past("float32")), dtype=np.float32)
        x = [_Producer(big), _Producer(big, lambda: x.pop())]
        with pytest.raises(pymizu.MizuError, match="size/capacity"):
            fh.send(x)
        assert fp.recv(timeout=0) is pymizu.TIMEOUT
        assert fh.send([_Producer(big), 1]) is None
        assert fp.recv(timeout=10)[1] == 1
    finally:
        fh.destroy()
        fp.destroy()


@pytest.mark.parametrize("n", [2, 1000, _past("float32")])
def test_foreign_container_exports_a_tensor_once(n):
    fh, fp = foreign_pair(CAPS_T)
    try:
        exports = []
        a = np.arange(2 * n, dtype=np.float32).reshape(2, n)
        x = _Producer(a, lambda: exports.append(None))
        # the same tensor twice, then one of another shape
        y = _Producer(a.T, lambda: exports.append(None))
        fh.send([x, {"k": x}, y])
        out = fp.recv(timeout=10)
        assert len(exports) == 3
        for got, want in ((out[0], a), (out[1]["k"], a), (out[2], a.T)):
            assert np.array_equal(np.asarray(got), want)
        # a refused value holds nothing
        refs = sys.getrefcount(x)
        with pytest.raises(pymizu.DeclinedError, match="no portable home"):
            fh.send([x, object()])
        assert sys.getrefcount(x) == refs
    finally:
        fh.destroy()
        fp.destroy()


def test_foreign_export_that_changes_a_later_element():
    fh, fp = foreign_pair(CAPS_T)
    try:
        a = np.ones((2, 3), dtype=np.float32)
        x = [_Producer(a, lambda: x.__setitem__(1, _Producer(2 * a))), None, 0]
        x[1] = _Producer(a)
        fh.send(x)
        out = fp.recv(timeout=10)
        assert np.array_equal(np.asarray(out[0]), a)
        assert np.array_equal(np.asarray(out[1]), 2 * a)
    finally:
        fh.destroy()
        fp.destroy()


@needs_torch
def test_foreign_relay_by_reference():
    fh, fp = foreign_pair(CAPS_T)
    try:
        fh.send(torch.arange(_past("float32"), dtype=torch.float32))
        out = fp.recv(timeout=10)
        ident = _tensor_ref(out)
        h2, p2 = foreign_pair(CAPS_T)
        try:
            h2.send(out)
            assert _tensor_ref(p2.recv(timeout=10)) == ident
            assert _zc(ident)[1] == REFHELD
        finally:
            h2.destroy()
            p2.destroy()
    finally:
        fh.destroy()
        fp.destroy()


# --- task frames -------------------------------------------------------------


@needs_torch
def test_submit_takes_tensors_without_pickling(pool):
    small = torch.arange(6, dtype=torch.int64).reshape(2, 3)
    big = torch.arange(_past("float32"), dtype=torch.float32)
    before = _pickle_dump_count()
    out = pool.submit(tensor_report, small, big, k=small.T).collect(timeout=30)
    assert _pickle_dump_count() == before
    assert out == [
        ["Tensor", "torch.int64", [2, 3], 15.0],
        ["Tensor", "torch.float32", [len(big)], float(big.sum())],
        ["Tensor", "torch.int64", [3, 2], 15.0],
    ]


@needs_torch
def test_executor_submit_takes_tensors(pool):
    ex = pymizu.PoolExecutor(pool)
    x = torch.arange(_past("float64"), dtype=torch.float64)
    before = _pickle_dump_count()
    out = ex.submit(tensor_report, x, k=x[:3]).result(timeout=30)
    assert _pickle_dump_count() == before
    assert out == [
        ["Tensor", "torch.float64", [len(x)], float(x.sum())],
        ["Tensor", "torch.float64", [3], 3.0],
    ]


def _frame_names(idents):
    return {i.split("[")[0] for i in idents}


@needs_torch
def test_two_tensors_share_one_region(pool):
    x = torch.arange(_past("float32"), dtype=torch.float32)
    y = np.arange(2 * _past("float64"), dtype=np.float64).reshape(2, -1)
    tiny = torch.ones(3)
    before = _pickle_dump_count()
    idents = pool.submit(tensor_refs, x, y, tiny).collect(timeout=30)
    assert _pickle_dump_count() == before
    assert len(_frame_names(idents)) == 1
    assert [i.split("[")[1] for i in idents] == ["1]", "2]", "3]"]
    out = pool.submit(tensor_report, x, y, tiny).collect(timeout=30)
    assert [row[0] for row in out] == ["Tensor", "ndarray", "Tensor"]
    assert out[1][3] == float(y.sum())


@needs_torch
def test_small_tensors_ride_the_stream(pool):
    xs = [torch.ones(8), np.ones((2, 2), dtype=np.float32)]
    before = _pickle_dump_count()
    assert pool.submit(tensor_refs, *xs).collect(timeout=30) == [None, None]
    assert _pickle_dump_count() == before


@needs_torch
def test_many_tensors_share_one_region(pool):
    big = torch.arange(_past("float32"), dtype=torch.float32)
    xs = [big] + [torch.full((4,), float(i)) for i in range(40)]
    before = _pickle_dump_count()
    idents = pool.submit(tensor_refs, *xs).collect(timeout=30)
    assert _pickle_dump_count() == before
    assert len(_frame_names(idents)) == 1
    assert [i[i.index("[") :] for i in idents] == [
        f"[{i}]" for i in range(1, len(xs) + 1)
    ]
    out = pool.submit(tensor_report, *xs).collect(timeout=30)
    assert [row[3] for row in out[1:]] == [4.0 * i for i in range(40)]


@needs_torch
def test_long_stream_joins_the_shared_region(pool):
    big = torch.arange(_past("float32"), dtype=torch.float32)
    filler = bytes(1 << 16)
    before = _pickle_dump_count()
    out = pool.submit(tensor_refs, filler, big, big[:2]).collect(timeout=30)
    assert _pickle_dump_count() == before
    assert len(_frame_names(out[1:])) == 1
    # entry 1 holds the stream
    assert out[0] is None and [i[-3:] for i in out[1:]] == ["[2]", "[3]"]
    report = pool.submit(tensor_report, big, k=np.full(3000, 2, "uint8"))
    assert [row[3] for row in report.collect(timeout=30)] == [
        float(big.sum()),
        6000.0,
    ]


def test_long_stream_without_a_region_leaf_spills_alone(pool):
    small = np.ones((2, 2), dtype=np.float32)
    before = _pickle_dump_count()
    out = pool.submit(tensor_refs, bytes(1 << 16), small).collect(timeout=30)
    assert _pickle_dump_count() == before
    assert out == [None, None]


@needs_torch
def test_relays_buffers_and_shared_tensors_keep_their_order(pool):
    n = _past("float32")
    live = pool.submit(torch_arange, n).collect(timeout=30)
    big = torch.ones(2, n)
    xs = [np.arange(4.0), torch.zeros(2), live, big, np.arange(3.0), live]
    idents = pool.submit(tensor_refs, *xs).collect(timeout=30)
    assert idents[2] == idents[5] == _tensor_ref(live)
    assert (idents[1][-3:], idents[3][-3:]) == ("[1]", "[2]")
    out = pool.submit(tensor_report, *xs).collect(timeout=30)
    total = float(live.sum())
    assert [row[3] for row in out] == [6.0, 0.0, total, 2.0 * n, 3.0, total]


@pytest.mark.parametrize("dtype", ["float64", "int32", "uint8", "complex128"])
def test_vector_beside_a_tensor_is_a_writable_entry(pair, dtype):
    h, p = pair
    vec = np.arange(_past(dtype)).astype(dtype)
    big = np.ones((2, _past("float32")), dtype=np.float32)
    small = np.arange(3.0)
    before = _pickle_dump_count()
    assert h.send(_task_frame(len, (small, vec, big), {})) is None
    _, args, _ = p.recv(timeout=10)
    assert _pickle_dump_count() == before
    assert np.array_equal(args[0], small) and _tensor_ref(args[0]) is None
    assert args[1].dtype == vec.dtype and np.array_equal(args[1], vec)
    assert args[1].flags.writeable
    assert [_tensor_ref(a)[-3:] for a in args[1:]] == ["[1]", "[2]"]
    # alone it keeps its own region, which relays by name
    assert h.send(_task_frame(len, (vec,), {})) is None
    _, (sole,), _ = p.recv(timeout=10)
    assert not sole.flags.writeable
    assert type(sole.base).__name__ == "_ShmView"


def test_other_buffers_keep_a_shared_task_on_pickle(pool):
    vec = np.arange(_past("float64"), dtype=np.float64)
    big = np.ones((2, _past("float32")), dtype=np.float32)
    for args in ((array.array("d", vec), big), (big, memoryview(vec))):
        before = _pickle_dump_count()
        out = pool.submit(tensor_refs, *args).collect(timeout=30)
        assert _pickle_dump_count() == before + 1
        assert out == [None, None]


def _table(n, extra=None):
    cols = [("i", list(range(n))), ("s", [f"s{k}" for k in range(n)])]
    return _pymizu._frame_rebuild(["i", "s"], cols, extra)


def _region(frame):
    return _pymizu._frame_debug(frame)["region"][0]


def test_frames_and_tensors_share_one_region(pair):
    h, p = pair
    n = _past("float32")
    big = np.arange(2 * n, dtype=np.float32).reshape(2, n)
    wide, tiny = _table(n), _table(3, ["a", "b", "c"])
    before = _pickle_dump_count()
    assert h.send(_task_frame(len, (wide, big), {"k": tiny})) is None
    _, (wide2, big2), kwargs = p.recv(timeout=10)
    tiny2 = kwargs.pop("k")
    assert _pickle_dump_count() == before
    ident = _tensor_ref(big2)
    name = ident.split("[")[0]
    assert ident.endswith("[2]")
    assert np.array_equal(big2, big)
    assert np.array_equal(wide2.to_dict()["i"], np.arange(n))
    assert wide2.to_dict()["s"][-1] == f"s{n - 1}"
    assert tiny2.to_dict()["s"] == ["s0", "s1", "s2"]
    assert tiny2.row_names == tiny.row_names
    # a nested Frame has no name of its own: it goes on by value
    assert h.send(_task_frame(len, (tiny2, wide2), {})) is None
    _, again, _ = p.recv(timeout=10)
    assert _zc(name)[1] == 0
    assert again[0].to_dict()["s"] == ["s0", "s1", "s2"]
    del big2, wide2
    gc.collect()
    _reap(h, p)
    assert _zc(name) == (1, 0)
    assert tiny2.to_dict()["i"].tolist() == [0, 1, 2]
    del tiny2
    gc.collect()
    assert _zc(name)[0] == 0


def test_sole_frame_still_relays_by_name(pair):
    h, p = pair
    assert h.send(_task_frame(len, (_table(_past("float32")),), {})) is None
    got = p.recv(timeout=10)[1][0]
    name = _region(got)
    # beside a shared region too, where it takes no entry
    big = np.ones((2, _past("float32")), dtype=np.float32)
    for args in ((got,), (got, big)):
        assert h.send(_task_frame(len, args, {})) is None
        again = p.recv(timeout=10)[1]
        assert _region(again[0]) == name
        assert _zc(name)[1] == REFHELD
    assert _tensor_ref(again[1]).endswith("[1]")


def test_frame_without_a_list_layout_pickles_the_task(pool):
    z = _pymizu._frame_rebuild(["z"], [("Z", [1j, 2j])], None)
    big = np.ones((2, _past("float32")), dtype=np.float32)
    before = _pickle_dump_count()
    out = pool.submit(identity, [z, big]).collect(timeout=30)
    assert _pickle_dump_count() == before + 1
    assert out[0].to_dict()["z"].tolist() == [1j, 2j]


@needs_torch
@pytest.mark.parametrize("long", [False, True])
def test_pickled_callable_keeps_region_arguments(pool, long):
    big = torch.arange(_past("float32"), dtype=torch.float32)
    fn = functools.partial(tensor_refs, *([b"x" * 2000] if long else []))
    before = _pickle_dump_count()
    pickle.dumps(fn)
    out = pool.submit(fn, big, np.ones(_past("float64"))).collect(timeout=30)
    assert _pickle_dump_count() == before + 1
    assert len(_frame_names(out[-2:])) == 1


@needs_torch
@pytest.mark.parametrize("task", [True, False], ids=["task", "container"])
def test_value_changed_by_an_export_is_not_published(pair, monkeypatch, task):
    h, p = pair
    export = torch.Tensor.__dlpack__
    hook = [None]

    def exporting(self, *args, **kwargs):
        act, hook[0] = hook[0], None
        if act is not None:
            act()
        return export(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "__dlpack__", exporting)
    big = torch.ones(_past("float32"))

    def swap(x):
        x[0] = torch.zeros(_past("float32"))

    for act, want in ((swap, [0.0, 1.0]), (list.clear, [])):
        x = [big, torch.ones(3)]
        value = _task_frame(len, (x,), {}) if task else {"k": x}
        hook[0] = functools.partial(act, x)
        before = _pickle_dump_count()
        assert h.send(value) is None
        out = p.recv(timeout=10)
        got = out[1][0] if task else out["k"]
        # the plan no longer matches the list, so the pickle fallback's view
        # of it wins
        assert _pickle_dump_count() == before + 1
        assert [float(t[0]) for t in got] == want


@needs_torch
def test_tensor_that_does_not_export_pickles_the_tuple(pool):
    x = torch.ones(4, requires_grad=True)
    before = _pickle_dump_count()
    out = pool.submit(tensor_report, x, torch.ones(2)).collect(timeout=30)
    assert _pickle_dump_count() == before + 1
    assert [row[3] for row in out] == [4.0, 2.0]


def test_leaf_relays_by_reference_both_ways(pool):
    n = _past("float32")
    x = np.arange(2 * n, dtype=np.float32).reshape(2, n)
    # the worker holds a leaf of the frame's region and returns it whole
    leaf = pool.submit(identity, x).collect(timeout=30)
    ident = _tensor_ref(leaf)
    assert ident.endswith("[1]")
    assert np.array_equal(leaf, x)
    assert _zc(ident)[1] == REFHELD
    before = _pickle_dump_count()
    assert pool.submit(tensor_refs, leaf).collect(timeout=30) == [ident]
    assert pool.submit(tensor_refs, [leaf, 1], k=leaf).collect(timeout=30) == [
        ident,
        None,
        ident,
    ]
    assert _pickle_dump_count() == before
    del leaf
    gc.collect()
    # the last by-name frame stays pinned until the submitter's next submit
    assert pool.submit(identity, 1).collect(timeout=30) == 1
    wait_until(lambda: (_zc(ident) or (0, 0))[0] == 0, 10, "a count leaked")


def test_frame_relay_outlives_its_dropped_sender(pool):
    x = np.ones((2, _past("float32")), dtype=np.float32)
    leaf = pool.submit(identity, x).collect(timeout=30)
    assert _tensor_ref(leaf) is not None
    task = pool.submit(tensor_report, leaf)
    del leaf
    gc.collect()
    assert task.collect(timeout=30)[0][3] == float(x.sum())


def test_numpy_arguments_share_one_region(pool):
    n = _past("float32")
    a = np.arange(2 * n, dtype=np.float32).reshape(2, n)
    b = np.arange(6, dtype=np.int16).reshape(2, 3)
    before = _pickle_dump_count()
    idents = pool.submit(tensor_refs, a, k=b).collect(timeout=30)
    out = pool.submit(tensor_report, a, b).collect(timeout=30)
    assert _pickle_dump_count() == before
    assert len(_frame_names(idents)) == 1
    assert [i[-3:] for i in idents] == ["[1]", "[2]"]
    assert out[0] == ["ndarray", "float32", [2, n], float(a.sum())]


@needs_torch
def test_spec_task_arguments(pool):
    small = torch.arange(6, dtype=torch.int16).reshape(2, 3)
    spec = pymizu.call("tests.helpers.tensor_report", small, k=small.T)
    assert pool.submit(spec).collect(timeout=30) == [
        ["Tensor", "torch.int16", [2, 3], 15.0],
        ["Tensor", "torch.int16", [3, 2], 15.0],
    ]
    # a live view's bytes go by identifier inside the task stream
    big = pool.submit(torch_arange, _past("float32")).collect(timeout=30)
    ident = _tensor_ref(big)
    spec = pymizu.call("tests.helpers.tensor_refs", big, [big[:2]])
    assert pool.submit(spec).collect(timeout=30) == [ident, None]
    spec = pymizu.call("tests.helpers.tensor_report", big)
    assert pool.submit(spec).collect(timeout=30) == [
        ["Tensor", "torch.float32", list(big.shape), float(big.sum())]
    ]


@needs_torch
@pytest.mark.parametrize("n", [16, _past("float32")])
@pytest.mark.parametrize("home", ["torch", "numpy"])
def test_spec_relays_arrive_as_the_type_sent(pool, home, n):
    # a leaf of a shared region has an identifier at either size
    leaf = torch.arange(2 * n, dtype=torch.float32).reshape(2, n)
    if home == "numpy":
        leaf = leaf.numpy()
    box = [torch.ones(_past("float32")), leaf]
    kept = pool.submit(identity, box).collect(timeout=30)[1]
    x = kept.numpy() if home == "torch" else torch.from_numpy(kept)
    ident = _tensor_ref(kept)
    assert ident is not None and _tensor_ref(x) == ident
    before = _pickle_dump_count()
    spec = pymizu.call("tests.helpers.tensor_report", x, k=x)
    row = [type(x).__name__, str(x.dtype), [2, n], float(x.sum())]
    assert pool.submit(spec).collect(timeout=30) == [row, row]
    spec = pymizu.call("tests.helpers.tensor_refs", x, k=x)
    assert ident not in pool.submit(spec).collect(timeout=30)
    # only a torch.Tensor past the gate takes a region of its own
    spec = pymizu.call("tests.helpers.tensor_refs", x)
    (own,) = pool.submit(spec).collect(timeout=30)
    assert own != ident
    assert (own is not None) == (home == "numpy" and n > 16)
    # sent as it arrived, or as a memoryview, it keeps its identifier
    spec = pymizu.call(
        "tests.helpers.tensor_refs", kept, memoryview(np.asarray(kept))
    )
    assert pool.submit(spec).collect(timeout=30) == [ident, ident]
    assert _pickle_dump_count() == before


@needs_torch
def test_spec_relay_of_a_region_without_a_home(pool):
    x = _Producer(np.ones(_past("float32"), dtype=np.float32))
    kept = pool.submit(pymizu.call("tests.helpers.identity", x)).collect(30)
    assert _tensor_ref(kept) is not None
    a = np.asarray(kept)
    for y in (a, torch.from_numpy(a)):
        spec = pymizu.call("tests.helpers.tensor_report", y)
        assert pool.submit(spec).collect(timeout=30) == [
            [type(y).__name__, str(y.dtype), list(y.shape), float(y.sum())]
        ]


@needs_torch
def test_spec_passes_one_large_tensor_by_region(pool):
    big = torch.arange(2 * _past("float32"), dtype=torch.float32)
    wide = big.reshape(2, -1).t()
    for x in (big, wide, _Producer(big.numpy())):
        spec = pymizu.call("tests.helpers.tensor_refs", x, 1.5)
        ident, scalar = pool.submit(spec).collect(timeout=30)
        assert ident is not None and "[" not in ident
        assert scalar is None
    spec = pymizu.call("tests.helpers.tensor_report", wide, k=torch.ones(2))
    assert pool.submit(spec).collect(timeout=30) == [
        ["Tensor", "torch.float32", list(wide.shape), float(wide.sum())],
        ["Tensor", "torch.float32", [2], 2.0],
    ]
    # one checkout a stream: with two large tensors neither remainder fits
    spec = pymizu.call("tests.helpers.tensor_refs", big, wide)
    assert pool.submit(spec).collect(timeout=30) == [None, None]


@needs_torch
def test_spec_exports_a_tensor_once(pool, monkeypatch):
    calls = []
    export = torch.Tensor.__dlpack__

    def counted(self, *args, **kwargs):
        calls.append(None)
        return export(self, *args, **kwargs)

    big = pool.submit(torch_arange, _past("float32")).collect(timeout=30)
    monkeypatch.setattr(torch.Tensor, "__dlpack__", counted)

    def exports(x):
        calls.clear()
        spec = pymizu.call("tests.helpers.tensor_refs", x)
        out = pool.submit(spec).collect(timeout=30)
        return out, len(calls)

    assert exports(torch.ones(3)) == ([None], 1)
    assert exports(big) == ([_tensor_ref(big)], 1)
    (ident,), calls_made = exports(torch.ones(_past("float32")))
    assert ident is not None and calls_made == 1
    # too long for a slot with no zero-copy candidate: sized, then rewritten
    assert exports(torch.ones(1000)) == ([None], 1)


@needs_torch
def test_region_result_relays_as_an_argument(pool):
    n = _past("float32")
    t = pool.submit(torch_arange, n).collect(timeout=30)
    ident = _tensor_ref(t)
    assert ident is not None and "[" not in ident
    assert pool.submit(tensor_refs, t).collect(timeout=30) == [ident]
    assert pool.submit(add_one_in_place, t).collect(timeout=30) == float(
        torch.arange(n, dtype=torch.float32).sum() + n
    )
    assert t[0] == 1.0


@needs_torch
@pytest.mark.parametrize("n", [5, FLOOR])
def test_container_result_does_not_pickle(single, n):
    before = single.submit(dump_count).collect(timeout=30)
    out = single.submit(torch_dict, n).collect(timeout=30)
    assert out["n"] == n and torch.equal(out["a"], torch.arange(float(n)))
    assert (_tensor_ref(out["a"]) is not None) == (n == FLOOR)
    assert single.submit(dump_count).collect(timeout=30) == before


def _same(x, y):
    """Equal in type and value, through containers."""
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return list(x) == list(y) and all(_same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(map(_same, x, y))
    if isinstance(x, np.ndarray):
        return x.dtype == y.dtype and x.shape == y.shape and (x == y).all()
    if torch is not None and isinstance(x, torch.Tensor):
        return x.dtype == y.dtype and torch.equal(x, y)
    return bool(x == y)


def _containers(n):
    t = torch.arange(n, dtype=torch.float32)
    return [
        (t, t + 1),
        [t, None, True, 3, 2.5, "s", b"b"],
        {"x": t, "y": t.reshape(-1, 1), 3: "int key"},
        ({"a": t}, [t.to(torch.int8), (1, 2)], t[:4]),
        {"batch": [{"x": t}, {"x": t + 1}]},
        (t, np.arange(float(n)), np.array(1.5), np.ones((2, 2), "int16")),
        (t[:3], np.arange(float(n))),
        (t, "x" * 5000),
    ]


@needs_torch
@pytest.mark.parametrize("which", range(8))
@pytest.mark.parametrize("n", [16, _past("float32")])
def test_containers_of_tensors_do_not_pickle(pair, n, which):
    x = _containers(n)[which]
    before = _pickle_dump_count()
    out = _send(pair, x)
    assert _pickle_dump_count() == before
    assert _same(x, out)

    def leaves(v):
        if isinstance(v, dict):
            v = list(v.values())
        if isinstance(v, (list, tuple)):
            return [i for e in v for i in leaves(e)]
        return [v] if isinstance(v, (np.ndarray, torch.Tensor)) else []

    got = leaves(out)
    assert all(a.flags.writeable for a in got if isinstance(a, np.ndarray))
    idents = {_tensor_ref(a) for a in got} - {None}
    assert len(_frame_names(idents)) == (n != 16)


@needs_torch
def test_container_with_a_frame(pair):
    n = _past("float32")
    out = _send(pair, {"t": torch.ones(2), "f": _table(n), "g": _table(2)})
    assert out["f"].to_dict()["s"][-1] == f"s{n - 1}"
    assert out["g"].to_dict()["i"].tolist() == [0, 1]
    assert _tensor_ref(out["t"]).endswith("[1]")
    before = _pickle_dump_count()
    out = _send(pair, (torch.ones(2), _table(n)))
    assert _pickle_dump_count() == before
    assert _region(out[1]) is not None


def test_containers_without_a_tensor_are_unchanged(pair):
    a = np.ones((2, _past("float32")), dtype=np.float32)
    before = _pickle_dump_count()
    out = _send(pair, (a, a))
    assert _pickle_dump_count() == before + 1
    assert _tensor_ref(out[0]) is None and out[0] is out[1]
    assert _send(pair, ([1, {"k": 2}], "s")) == ([1, {"k": 2}], "s")
    assert _pickle_dump_count() == before + 1


@needs_torch
def test_container_outside_the_grammar_pickles(pair):
    t = torch.ones(3)
    shared = [t]
    cases = [
        (t, object),
        (t, np.float64(1.5)),
        (t, bytearray(b"x")),
        (t, array.array("d", [1.0])),
        (t, np.asfortranarray(np.ones((2, 3)))),
        (t, torch.ones(2, requires_grad=True)),
        (t, torch.nn.Parameter(torch.ones(2))),
        (t, 1 << 70),
        [[[[[t]]]]],
        [t] * 65,
        {"a": shared, "b": shared},
    ]
    for x in cases:
        before = _pickle_dump_count()
        out = _send(pair, x)
        assert _pickle_dump_count() == before + 1
        assert _same(x, out)
    assert out["a"] is out["b"]
    # four levels are inside it, and a flat tuple is a value
    pair_ = (1, 2)
    for x in ([[[[t]]]], [t] * 64, {"a": pair_, "b": pair_, "t": t}):
        before = _pickle_dump_count()
        assert _same(x, _send(pair, x))
        assert _pickle_dump_count() == before


@needs_torch
def test_container_tensors_arrive_independent(pair):
    t = torch.zeros(_past("float32"))
    a, b, c = _send(pair, (t, t, t[:2]))
    a[0] = 1.0
    assert (float(b[0]), float(c[0]), float(t[0])) == (0.0, 0.0, 0.0)


@needs_torch
def test_container_relays_of_one_region_share_it(pair):
    h, p = pair
    live = _send(pair, torch.zeros(_past("float32")))
    assert p.send([live, live, live[1:]]) is None
    a, b, c = h.recv(timeout=10)
    assert _tensor_ref(a) == _tensor_ref(b) == _tensor_ref(live)
    a[1] = 1.0
    assert (float(b[1]), float(live[1]), float(c[0])) == (1.0, 1.0, 0.0)


@needs_torch
def test_container_relays_outlive_a_changed_list(pair):
    h, p = pair
    live = _send(pair, torch.arange(_past("float32"), dtype=torch.float32))
    frame = _send(pair, _table(_past("float32")))
    ident, table = _tensor_ref(live), _region(frame)
    total = float(live.sum())
    x = [live, live.numpy(), frame, torch.ones(2)]
    before = _pickle_dump_count()
    assert h.send(x) is None
    assert _pickle_dump_count() == before
    x.clear()
    del live, frame
    gc.collect()
    _reap(p, h)
    a, b, f, _ = p.recv(timeout=10)
    assert _tensor_ref(a) == _tensor_ref(b) == ident
    assert type(a) is torch.Tensor and type(b) is np.ndarray
    assert _region(f) == table
    assert float(a.sum()) == total and f.to_dict()["i"][-1] == len(a) - 1
    del a, b, f
    gc.collect()
    _reap(h, p)
    assert _zc(ident)[0] == _zc(table)[0] == 0


@needs_torch
def test_container_region_lives_until_its_last_leaf(pair):
    h, p = pair
    n = _past("float32")
    out = _send(pair, {"big": torch.ones(n), "v": np.ones(n), "s": "x" * 999})
    ident = _tensor_ref(out["v"])
    _reap(h, p)
    del out["big"]
    gc.collect()
    assert _zc(ident) == (1, 0)
    assert out["v"].sum() == n
    del out
    gc.collect()
    assert _zc(ident)[0] == 0


@needs_torch
def test_container_peer_without_the_bit_pickles():
    h, p = _python_peer_without_tensors()
    try:
        x = (torch.ones(_past("float32")), 1)
        before = _pickle_dump_count()
        assert h.send(x) is None
        assert _pickle_dump_count() == before + 1
        assert _same(x, p.recv(timeout=10))
    finally:
        h.destroy()
        p.destroy()


def test_worker_keeps_a_leaf_and_the_region_with_it(single):
    x = np.ones((2, _past("float32")), dtype=np.float32)
    ident = single.submit(tensor_keep, x).collect(timeout=30)
    assert ident.endswith("[1]")
    # the next submit releases the producer's loan: the worker's view alone
    # holds the region
    assert single.submit(identity, 1).collect(timeout=30) == 1
    assert _zc(ident)[0] == 1
    assert single.submit(tensor_drop).collect(timeout=30) == 0
    wait_until(lambda: (_zc(ident) or (0, 0))[0] == 0, 10, "held")


@needs_torch
def test_home_byte_decides_a_fresh_worker_home():
    fresh = pymizu.Pool.create(1)
    try:
        data = np.arange(4, dtype=np.float32).tobytes()
        neutral = _tensor_view(mizt_layout(2, 32, 0, [4], [1], data))
        assert fresh.submit(torch_in_modules).collect(timeout=30) is False
        out = fresh.submit(tensor_report, neutral).collect(timeout=30)
        assert out == [["ndarray", "float32", [4], 6.0]]
        assert fresh.submit(torch_in_modules).collect(timeout=30) is False
        out = fresh.submit(tensor_report, torch.ones(4)).collect(timeout=60)
        assert out == [["Tensor", "torch.float32", [4], 4.0]]
        assert fresh.submit(torch_in_modules).collect(timeout=30) is True
    finally:
        fresh.stop()


def test_frame_region_lives_until_its_last_view(pair):
    h, p = pair
    n = _past("float32")
    a = np.arange(2 * n, dtype=np.float32).reshape(2, n)
    b = np.arange(6, dtype=np.int16).reshape(2, 3)
    before = _pickle_dump_count()
    assert h.send(_task_frame(tensor_report, (a,), {"k": b})) is None
    fn, args, kwargs = p.recv(timeout=10)
    assert _pickle_dump_count() == before
    assert fn is tensor_report
    ia, ib = _tensor_ref(args[0]), _tensor_ref(kwargs["k"])
    assert _frame_names([ia, ib]) == {ia.split("[")[0]}
    assert (ia[-3:], ib[-3:]) == ("[1]", "[2]")
    assert np.array_equal(args[0], a) and np.array_equal(kwargs["k"], b)
    _reap(h, p)
    assert _zc(ia) == (1, 0)
    del args
    gc.collect()
    assert _zc(ia) == (1, 0)
    assert np.array_equal(kwargs["k"], b)
    del kwargs
    gc.collect()
    assert _zc(ia)[0] == 0


def _s(text):
    raw = text.encode()
    return b"s" + len(raw).to_bytes(4, "little") + raw


def _leaf_frame(*leaves):
    return (
        b"Pk\x00"
        + _s("builtins")
        + _s("len")
        + b"t"
        + len(leaves).to_bytes(4, "little")
        + b"".join(leaves)
        + b"d"
        + (0).to_bytes(4, "little")
    )


def _named(tag, name):
    raw = name.encode() if isinstance(name, str) else name
    return tag + bytes([len(raw)]) + raw


def _ref_frame(ident, home=0):
    return _leaf_frame(_named(b"R" + bytes([home]), ident))


def test_hostile_tensor_references(pair):
    h, p = pair
    n = _past("float32")
    h.send(_task_frame(len, (np.zeros((2, n), dtype=np.float32),), {}))
    _, args, _ = p.recv(timeout=10)
    ident = _tensor_ref(args[0])
    name = ident.split("[")[0]
    assert _read_stream(_ref_frame(ident))[1][0].shape == (2, n)
    frame = _pymizu._frame_rebuild(["g"], [("g", [0.5] * n)], None)
    assert h.send(frame) is None
    got = p.recv(timeout=10)
    table = _pymizu._frame_debug(got)["region"][0]
    count = _zc(ident)
    for bad in (
        name,
        name + "[2]",
        name + "[1,1]",
        name + "[0]",
        name + "[1",
        table,
        table + "[1]",
    ):
        with pytest.raises(pymizu.MizuError, match="corrupt"):
            _read_stream(_ref_frame(bad))
    with pytest.raises(pymizu.MizuError, match="corrupt"):
        _read_stream(_ref_frame(b""))
    with pytest.raises(pymizu.MizuError, match="corrupt"):
        _read_stream(_ref_frame(ident, 3))
    # a leaf whose layout no longer validates
    addr = args[0].__array_interface__["data"][0]
    reserved = ctypes.c_uint8.from_address(addr - 128 + 41)
    reserved.value = 1
    try:
        with pytest.raises(pymizu.MizuError, match="corrupt"):
            _read_stream(_ref_frame(ident))
    finally:
        reserved.value = 0
    assert _zc(ident) == count


def test_hostile_shared_tensor_regions(pair):
    h, p = pair
    n = _past("float32")
    a = np.arange(2 * n, dtype=np.float32).reshape(2, n)
    h.send(_task_frame(len, (a, np.ones((2, 2), dtype=np.int16)), {}))
    _, args, _ = p.recv(timeout=10)
    name = _tensor_ref(args[0]).split("[")[0]
    h.send(np.arange(2 * n, dtype=np.float32).reshape(2, n))
    single = p.recv(timeout=10)
    frame = _pymizu._frame_rebuild(["g"], [("g", [0.5] * n)], None)
    assert h.send(frame) is None
    got = p.recv(timeout=10)
    table = _pymizu._frame_debug(got)["region"][0]
    counts = [_zc(i) for i in (name, _tensor_ref(single), table)]
    entries = _leaf_frame(b"N", b"N")

    def prefixed(region, stream=entries):
        return b"P" + _named(b"S", region) + stream[1:]

    out = _read_stream(prefixed(name))[1]
    assert np.array_equal(out[0], a) and out[1].tolist() == [[1, 1], [1, 1]]
    del out
    for bad in (
        entries,
        prefixed(name, _leaf_frame(b"N")),
        prefixed(name, _leaf_frame(b"N", b"N", b"N")),
        prefixed(name, _leaf_frame()),
        prefixed(name, _leaf_frame(_named(b"S", name), b"N")),
        prefixed(name, prefixed(name)),
        # entry 1 is a tensor, not a stream
        prefixed(name, b"P"),
        prefixed(b""),
        prefixed(name + "[1]"),
        prefixed(_tensor_ref(single)),
        prefixed(table),
        prefixed(table, b"P"),
        b"PS",
        b"PS\xff" + name.encode(),
    ):
        with pytest.raises(pymizu.MizuError, match="corrupt"):
            _read_stream(bad)
    gc.collect()
    assert [_zc(i) for i in (name, _tensor_ref(single), table)] == counts


def test_hostile_stream_entry(pair):
    h, p = pair
    n = _past("float32")
    big = np.ones((2, n), dtype=np.float32)
    nested = _table(2)
    assert h.send(_task_frame(len, (big, nested, "x" * 5000), {})) is None
    _, args, _ = p.recv(timeout=10)
    name = _tensor_ref(args[0]).split("[")[0]
    assert _tensor_ref(args[0]).endswith("[2]")
    form = b"P" + _named(b"S", name)
    count = _zc(name)
    assert _read_stream(form)[1][2] == "x" * 5000
    shm = args[0].__array_interface__["data"][0] - 128
    offs = ctypes.c_int64.from_address
    base = next(
        b
        for b in range(shm - 64, shm - (1 << 20), -64)
        if ctypes.c_uint32.from_address(b).value == 0x4D495A4C
    )

    def poked(addr, kind, value):
        cell = kind.from_address(addr)
        old, cell.value = cell.value, value
        try:
            with pytest.raises(pymizu.MizuError, match="corrupt"):
                _read_stream(form)
        finally:
            cell.value = old

    entry = base + _pymizu.MIZU_HEADER_SIZE
    body = base + offs(entry).value
    # the stream names a region again, is not raw bytes, is longer than its
    # span or shorter than its content
    assert ctypes.string_at(body, 1) == b"k"
    poked(body, ctypes.c_uint8, ord("S"))
    poked(body, ctypes.c_uint8, ord("N"))
    poked(entry + 16, ctypes.c_int32, 14)
    poked(entry + 24, ctypes.c_int64, 0)
    poked(entry + 8, ctypes.c_int64, offs(entry + 8).value - 1)
    # the nested Frame's node loses its data.frame attributes
    node = base + offs(entry + 64).value
    poked(node + 16, ctypes.c_int64, 0)
    assert _read_stream(form)[1][1].to_dict()["s"] == ["s0", "s1"]
    gc.collect()
    assert _zc(name) == count


def test_truncated_inline_tensor_leaf():
    layout = mizt_layout(2, 32, 1, [2], [1], bytes(8))
    head = b"Pk\x00" + _s("builtins") + _s("len") + b"t"
    head += (1).to_bytes(4, "little") + b"T"
    tail = b"d" + (0).to_bytes(4, "little")
    assert _read_stream(head + layout + tail)[1][0].tolist() == [0.0, 0.0]
    with pytest.raises(pymizu.MizuError, match="corrupt"):
        _read_stream(head + layout[:-1])


@needs_torch
def test_dropping_a_received_tensor_off_the_main_thread(pair):
    out = _send(pair, torch.arange(_past("float32"), dtype=torch.float32))
    ident = _tensor_ref(out)
    live = _tensor_live()
    box = [out]
    total = float(out.sum())
    del out
    assert backward_frees(box[0]) == total
    t = threading.Thread(target=box.clear)
    t.start()
    t.join()
    gc.collect()
    assert _tensor_live() == live - 1
    assert _tensor_ref(torch.ones(2)) is None
    assert ident is not None


# --- homes without torch or numpy --------------------------------------------


def _run_blocked(tmp_path, blocked, script):
    for name in blocked:
        (tmp_path / f"{name}.py").write_text(
            f'raise ImportError("{name} blocked by test")\n'
        )
    env = dict(os.environ)
    prev = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(tmp_path) if not prev else str(tmp_path) + os.pathsep + prev
    )
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env=env,
        cwd=pathlib.Path(__file__).parent.parent,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr


_NO_BACKEND_PRELUDE = """
    import struct

    from pymizu import _pymizu
    from tests.helpers import chan_pair, mizt_layout

    F32 = (2, 32)
    BF16 = (4, 16)
    N = _pymizu.MIZU_ZC_FLOOR // 4 + 1

    def view(dtype, home, n):
        width = dtype[1] // 8
        return _pymizu._tensor_view(
            mizt_layout(*dtype, home, [n], [1], bytes(n * width))
        )

    h, p = chan_pair()

    def send(x):
        h.send(x)
        return p.recv(timeout=10)
"""


def test_without_torch_a_torch_home_falls_to_numpy(tmp_path):
    _run_blocked(
        tmp_path,
        ["torch"],
        _NO_BACKEND_PRELUDE
        + """
    import numpy as np

    for n in (4, N):
        for home in (0, 1, 2):
            out = send(view(F32, home, n))
            assert type(out) is np.ndarray and out.dtype == np.float32
            assert out.shape == (n,) and out.flags.writeable
            assert (_pymizu._tensor_ref(out) is not None) == (n == N)
        # bfloat16 has no buffer format: the neutral view
        out = send(view(BF16, 1, 2 * n))
        assert type(out) is _pymizu._TensorView and out.dtype == "bfloat16"
        assert (out.identifier is not None) == (n == N)
    # the failed import is remembered and nothing else breaks
    assert send(view(F32, 1, 4)).tolist() == [0.0] * 4
    """,
    )


def test_without_numpy_or_torch_the_view_is_the_home(tmp_path):
    _run_blocked(
        tmp_path,
        ["torch", "numpy"],
        _NO_BACKEND_PRELUDE
        + """
    for n in (4, N):
        for home in (0, 1, 2):
            out = send(view(F32, home, n))
            assert type(out) is _pymizu._TensorView and out.home == home
            assert out.shape == (n,) and out.dtype == "float32"
            mv = memoryview(out)
            assert mv.format == "f" and not mv.readonly
            mv[0] = 2.0
            # a bare region view relays by reference; a copy by value
            back = send(out)
            assert memoryview(back)[0] == 2.0
            assert (out.identifier is not None) == (n == N)
            assert back.identifier == out.identifier
    """,
    )
