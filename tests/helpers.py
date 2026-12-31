"""Importable task callables for the pool tests.

Task callables ride pickle by reference under stock pickle, so the worker
processes must import them: they live here (``tests.helpers``) rather than
in the test module. The repo-root conftest.py puts the root on sys.path in
the test process; a spawned worker's sys.path[0] is the repo root already.
"""

import array
import ctypes
import gc
import os
import pickle
import random
import signal
import struct
import sys
import threading
import time
from contextlib import contextmanager

import pymizu
from pymizu import _pymizu

CAPS_R = _pymizu.MIZU_CAP_MIZS | _pymizu.MIZU_CAP_ATTRS | _pymizu.MIZU_CAP_MIZL
CAPS_R_REF = CAPS_R | _pymizu.MIZU_CAP_MIZL_REF
CAPS_R_TASKREF = CAPS_R_REF | _pymizu.MIZU_CAP_TASKREF
FOREIGN_SLOT = 1024
FOREIGN_ARENA = 1 << 16
CHURN_FALLBACK = sys.platform == "linux"
INT_BOUNDARY_VALUES = (
    -(1 << 63),
    -(1 << 31) - 1,
    -(1 << 31),
    -(1 << 30),
    -((1 << 30) - 1),
    (1 << 30) - 1,
    1 << 30,
    (1 << 31) - 1,
    1 << 31,
    (1 << 63) - 1,
)
PAST_INT64_VALUES = (1 << 63, -(1 << 63) - 1)


def region_name(suffix):
    prefix = "Local\\mizu_" if os.name == "nt" else "/mizu_"
    if isinstance(suffix, bytes):
        return prefix.encode() + suffix
    return prefix + suffix


try:
    import numpy as np
except ImportError:
    np = None  # test_no_numpy's shim: this module must still import


def raw_pool(
    max_workers=1,
    max_submitters=8,
    injection_cap=64,
    per_worker_cap=64,
    result_slots=64,
    slot_size=512,
):
    return _pymizu._pool_new(
        max_workers,
        max_submitters,
        injection_cap,
        per_worker_cap,
        result_slots,
        slot_size,
    )


def kill_pid(pid):
    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))


def kill_and_reap(ch):
    ch._proc.kill()
    assert ch.close() is True
    ch._proc.wait(timeout=10)
    pymizu.prune()


@contextmanager
def r_view_peer(sends, launcher):
    src = sends + "\nmizu::mizu_recv(ch, timeout = 30)\n"
    ch = pymizu.Channel.create(src, launcher=launcher)
    try:
        yield ch
        ch.send("ack")
    finally:
        ch.close()


def _check_export(value, export, check):
    exported = export(value)
    check(exported)


def export_then_ack(ch, value, export, check, ack=b""):
    _check_export(value, export, check)
    del value
    gc.collect()
    ch.send(ack)


def _exporter(arr):
    base = getattr(arr, "base", None)
    while base is not None and not hasattr(base, "refcount"):
        base = getattr(base, "base", None)
    return base


def fill_ring(handle, frame):
    try:
        while True:
            handle.submit(frame, 0)
    except pymizu.SubmitTimeoutError:
        pass


def result_inline_budget(pool):
    return pool.info()["slot_size"] - _pymizu.MIZU_RS_HDR_SIZE


def region_n(pool):
    inline_max = pool.info()["slot_size"] - _pymizu.MIZU_ENTRY_HDR_SIZE
    return 4 * inline_max


def past_floor(dtype, floor=_pymizu.MIZU_ZC_FLOOR):
    return floor // np.dtype(dtype).itemsize + 1


def err_detail_budget(inline_max, remote_type, message):
    def encoded_floor(text, cap):
        data = text.encode()
        if len(data) <= cap:
            return len(data)
        return len(data[:cap].decode(errors="ignore").encode())

    avail = max(inline_max - _pymizu.MIZU_IX_ERR_OVERHEAD, 0)
    type_n = encoded_floor(
        remote_type, min(avail, _pymizu.MIZU_IX_ERR_TYPE_SHARE)
    )
    message_n = encoded_floor(message, min(inline_max // 2, avail - type_n))
    return avail - type_n - message_n


def _ix_value_end(stream, pos):
    tag = stream[pos]
    if tag == 0x00:
        return pos + 1
    if tag == 0x01:
        return pos + 2
    if tag in (0x02, 0x03):
        return pos + 9
    if tag == 0x04:
        n = int.from_bytes(stream[pos + 1 : pos + 5], "little", signed=True)
        return pos + 5 + max(n, 0)
    if tag == 0x05:
        n = int.from_bytes(stream[pos + 1 : pos + 9], "little")
        return pos + 9 + n
    if tag == 0x0E:
        n = int.from_bytes(stream[pos + 1 : pos + 9], "little")
        return pos + 9 + n * 8
    if 0x06 <= tag <= 0x0A:
        n = int.from_bytes(stream[pos + 1 : pos + 9], "little")
        width = (4, 4, 8, 16, 1)[tag - 0x06]
        return pos + 9 + n * width
    if tag == 0x0B:
        n = int.from_bytes(stream[pos + 1 : pos + 9], "little")
        pos += 9
        for _ in range(n):
            size = int.from_bytes(stream[pos : pos + 4], "little", signed=True)
            pos += 4 + max(size, 0)
        return pos
    if tag == 0x0C:
        n = int.from_bytes(stream[pos + 1 : pos + 9], "little")
        pos += 9
        for _ in range(n):
            pos = _ix_value_end(stream, pos)
        return pos
    if tag == 0x0D:
        n = int.from_bytes(stream[pos + 1 : pos + 9], "little")
        pos += 9
        for _ in range(n):
            size = int.from_bytes(stream[pos : pos + 4], "little")
            pos += 4 + size
            pos = _ix_value_end(stream, pos)
        return pos
    if tag == 0x0F:
        pos = _ix_value_end(stream, pos + 1)
        return _ix_value_end(stream, pos)
    if tag == 0x10:
        return pos + 17
    if tag == 0x13:
        return pos + 2 + stream[pos + 1]
    raise ValueError(f"unsupported interop tag 0x{tag:02x}")


def task_field_offsets(stream, offset=None):
    if offset is None:
        offset = 2 if stream[:2] == b"I\x01" else 0
    assert stream[offset] == 0x12
    assert stream[offset + 2] in (0, 1)
    code = offset + 13
    positional = _ix_value_end(stream, code)
    named = _ix_value_end(stream, positional)
    assert stream[named] == 0x0D
    n = int.from_bytes(stream[named + 1 : named + 9], "little")
    pos = named + 9
    keys = []
    key_ends = []
    for _ in range(n):
        size = int.from_bytes(stream[pos : pos + 4], "little")
        keys.append(pos + 4)
        pos += 4 + size
        key_ends.append(pos)
        pos = _ix_value_end(stream, pos)
    return {
        "code": code,
        "code_value": code + 5,
        "positional": positional,
        "named": named,
        "keys": keys,
        "key_ends": key_ends,
        "end": pos,
    }


def square(x):
    return x * x


def identity(x):
    return x


def registry_value():
    return "reference"


def _pep562_value():
    return "pep562"


_pep562_value.__qualname__ = "pep562_value"


class TaskNamespace:
    @staticmethod
    def nested_value():
        return "nested"


def __getattr__(name):
    if name == "pep562_value":
        return _pep562_value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def batch_result(values):
    from pymizu import _pymizu

    return _pymizu._batch_result(values)


def modules_loaded(names):
    """Which of `names` the worker has imported."""
    return sorted(n for n in names if n in sys.modules)


def busy(i):
    time.sleep(0.05)
    return i * 2


def slow(i):
    time.sleep(0.3)
    return i


def touch_then_sleep(marker, t):
    """Signal to the submitter that execution started, then sleep: the
    deterministic stand-in for a sleep before pool.stop(), whose budget a
    worker's claim latency can exceed on a loaded runner. The marker
    carries the start on the monotonic clock (system-wide on every
    platform), so a test can measure from the task's own start rather
    than from the moment its GIL-contended main thread noticed it."""
    with open(marker, "w") as f:
        f.write(repr(time.monotonic()))
    time.sleep(t)
    return 0


def raise_long(msg):
    raise ValueError(msg)


class UnprintableError(Exception):
    def __str__(self):
        raise RuntimeError("cannot print")


def raise_unprintable():
    raise UnprintableError("never seen")


def raise_deep(n, msg):
    if n <= 0:
        raise ValueError(msg)
    return raise_deep(n - 1, msg)


class ALongExceptionNameForEnvelopeSizingPastTheBudgetBoundary(Exception):
    pass


def raise_long_named(n):
    raise ALongExceptionNameForEnvelopeSizingPastTheBudgetBoundary("y" * n)


LongNamedError = type("A" + "x" * 249, (Exception,), {})


def raise_long_named_short_message(message_n):
    # the type name alone carries the envelope past the budget, so the
    # fixed fallback still lands when the message cut is a no-op
    raise LongNamedError("y" * message_n)


def raise_with_surrogate_message():
    # a lone surrogate in the message: the private envelope's truncate
    # blanks rather than escapes (the 'I' err stream's dual)
    raise ValueError("x" * 600 + "\udcff")


def raise_with_nonint_map_index():
    # a _pymizu_map_index that is not an int: the error publish drops the
    # annotation silently rather than carrying it as the runner's index
    e = ValueError("boom")
    e._pymizu_map_index = 1.5
    raise e


class Unpicklable:
    def __reduce__(self):
        raise TypeError("cannot pickle Unpicklable")


def _fail_on_unpickle():
    raise ValueError("pymizu: test unpickle failure")


class FailOnUnpickle:
    """A deterministic read decline: unpickling raises a plain Exception on
    the host — the content failure a channel read consumes. Pickler-
    agnostic: the reconstruction callable is importable, so stock pickle
    and cloudpickle both store it by reference."""

    def __reduce__(self):
        return (_fail_on_unpickle, ())


def _fail_on_unpickle_buffer(_):
    _fail_on_unpickle()


class FailOnUnpickleBuffer:
    def __reduce__(self):
        return (
            _fail_on_unpickle_buffer,
            (pickle.PickleBuffer(bytearray(b"x" * 2048)),),
        )


class ReduceOnce:
    reduce_calls = 0

    def __init__(self, data):
        self.data = bytearray(data)

    def __reduce__(self):
        type(self).reduce_calls += 1
        return (ReduceOnce, (pickle.PickleBuffer(self.data),))


class ReduceAndSleep:
    def __init__(self, value, started=None, delay=0):
        self.value = value
        self.started = started
        self.delay = delay
        self.reduce_calls = 0

    def __reduce__(self):
        self.reduce_calls += 1
        if self.started is not None:
            self.started.set()
        time.sleep(self.delay)
        return (int, (self.value,))


def _exit_on_unpickle_buffer(_):
    raise SystemExit(0)


class ExitOnUnpickleBuffer:
    def __reduce__(self):
        return (
            _exit_on_unpickle_buffer,
            (pickle.PickleBuffer(bytearray(b"x" * 2048)),),
        )


class _MutateOnReduce:
    def __init__(self, owner):
        self.owner = owner

    def __reduce__(self):
        self.owner.data[0] = 99
        return (str, ("late",))


class SnapshotBox:
    def __init__(self, data, label):
        self.data = bytearray(data)
        self.label = label

    def __reduce__(self):
        return (
            SnapshotBox,
            (pickle.PickleBuffer(self.data), _MutateOnReduce(self)),
        )


class ExitOnUnpickle:
    """A deterministic control-flow decline: unpickling calls sys.exit(0),
    raising SystemExit on the host — the BaseException tier a channel read
    must never consume (the slot is kept, so the failure reproduces)."""

    def __reduce__(self):
        return (sys.exit, (0,))


def make_fail_on_unpickle():
    return FailOnUnpickle()


class BadCallable:
    """A callable whose pickle fails: a submit_batch item that cannot
    stage (P-05)."""

    def __call__(self):
        return 1

    def __reduce_ex__(self, proto):
        raise TypeError("unpicklable on purpose")


class BufferFailAfterFirst:
    """A PEP 688 exporter whose __buffer__ fails past a call budget. The
    task frame negotiates once per leaf (the size pass's open view is
    carried into the write pass), so fail_after=0 declines at the size
    pass and any larger budget stages. The layout tree's walk probes
    twice per pass, so its write-pass failure wants fail_after=3."""

    def __init__(self, a, fail_after=1):
        self.a = a
        self.calls = 0
        self.fail_after = fail_after

    def __buffer__(self, flags):
        self.calls += 1
        if self.calls > self.fail_after:
            raise BufferError("export refused")
        return memoryview(self.a)

    def __release_buffer__(self, view):
        view.release()


def first_leaves(x, xs, d, big):
    return pickle.loads(pickle.dumps((x, xs[0], d["k"])))


def two_buffers(a, b):
    """Two buffer arguments' arrival forms: read-only flags and sums."""
    return (
        not a.flags.writeable,
        not b.flags.writeable,
        float(a.sum()),
        float(b.sum()),
    )


def sum_two(a, b):
    """b is a BufferFailAfterFirst: its .a rides the pickle."""
    return float(a.sum() + b.a.sum())


def make_unpicklable():
    return Unpicklable()


def big_array(n):
    """A large vector: crosses back as a zero-copy view (SHM_VEC)."""
    import numpy as np

    return np.arange(n, dtype=np.float64)


def make_nd_array():
    return np.arange(120000, dtype=np.float64).reshape(300, 400)


def array_and_data_len(a, box):
    return float(a.sum() + len(box.data))


def ret_int64_array():
    """A numpy int64 array: an identity dtype for the raw tiers (pool
    results ride the memcpy raw tier — the conversion pass is
    channel-scoped, and int64 no longer needs it)."""
    import numpy as np

    return np.array([1, 2, 3], dtype=np.int64)


def ret_arrow_nulls():
    """A pyarrow array with a null (pool results keep the pickle path)."""
    import pyarrow as pa

    return pa.array([1, None, 3], type=pa.int32())


def array_sum(a):
    return float(a.sum())


def fanout(n):
    """Nested fan-out: submit n subtasks on the worker's own pool handle
    and collect them (nested collect helps instead of parking)."""
    pool = pymizu.current_pool()
    tasks = [pool.submit(square, i) for i in range(n)]
    return sum(t.collect() for t in tasks)


def nested_reduce():
    pool = pymizu.current_pool()
    value = ReduceAndSleep(7)
    return pool.submit(identity, value).collect(), value.reduce_calls


def rand_elt(i):
    """A draw from the worker's stdlib random stream (seeded maps)."""
    return random.random()


def rand_shift(v, k):
    """A draw from the worker's stdlib random stream plus k (seeded maps
    with args)."""
    return random.random() + k


def np_rand_elt(i):
    """A draw from the element's per-element numpy Generator (seeded
    maps): pymizu.current_rng() inside the task."""
    return pymizu.current_rng().random()


def np_rand_pair(i):
    """Two draws plus the memo identity: two calls in one element
    continue one stream (the same Generator object)."""
    rng = pymizu.current_rng()
    return (
        rng.random(),
        pymizu.current_rng().random(),
        rng is pymizu.current_rng(),
    )


def current_rng_or_none(*_):
    """pymizu.current_rng() outside a seeded map element: None."""
    return pymizu.current_rng()


def fail_at(i, bad):
    if i == bad:
        raise ValueError(f"element {i}")
    return i


def fail_on(i, marks):
    """Fail on every marked element (multi-error fail-fast tests)."""
    if i in marks:
        raise ValueError(f"element {i}")
    return i


def sleep_on(i, marks, t=0.3):
    """Sleep on the marked elements, so those chunks complete last."""
    if i in marks:
        time.sleep(t)
    return i


def delayed_second_runner(region_name, ordinal, gen, seed_spec):
    """Delay ordinal 1 before opening its region, after its task claim."""
    from pymizu import _map

    if ordinal == 1:
        time.sleep(1)
    return _map._runner(region_name, ordinal, gen, seed_spec)


def map_ctx_names(_):
    """The worker's map-context cache keys."""
    from pymizu import _map

    return list(_map._ctx_cache)


def map_row_write_report(row, _pad=None):
    base = row.base
    report = (
        row.tolist(),
        bool(row.flags.writeable),
        row.dtype.str,
        type(base).__name__,
        base.shape,
        base.__array_interface__["data"][0],
        row.__array_interface__["data"][0],
    )
    row[...] = -7
    return report


def nested_stale_runner(marker):
    """Run a stale runner on the map region named by marker, counting opens."""
    from pymizu import _map

    deadline = time.monotonic() + 10
    while True:
        try:
            with open(marker) as f:
                name = f.read()
        except FileNotFoundError:
            name = ""
        if name:
            break
        assert time.monotonic() < deadline
        time.sleep(0.001)

    opens = 0
    map_open = _map._pymizu._map_open

    def counted_open(name):
        nonlocal opens
        opens += 1
        return map_open(name)

    _map._pymizu._map_open = counted_open
    try:
        # The one-shot map is generation 0; generation 1 claims no morsel.
        out = _map._runner_ix(name, 0, 1, None)
    finally:
        _map._pymizu._map_open = map_open
    assert out == _map._pymizu._map_result([], [])
    return opens


def sleep_then(i, t):
    time.sleep(t)
    return i


def kill_at(i, bad):
    """Die mid-map (the worker process exits without publishing)."""
    if i == bad:
        os._exit(1)
    return i


def raise_system_exit():
    """A task's BaseException escapes the exec hook (hard crash)."""
    raise SystemExit(3)


def raise_keyboard_interrupt():
    """The KeyboardInterrupt tier of a task's BaseException escape."""
    raise KeyboardInterrupt


def fail_with_map_index(i, idx):
    """An error annotated with an in-flight element index, as a map
    runner's batch loop does: the error envelope carries it as the
    fourth tuple element."""
    try:
        raise ValueError(f"element {i}")
    except ValueError as e:
        e._pymizu_map_index = idx
        raise


def nested_map(n):
    """A map inside a task, on the evaluating worker's own pool handle."""
    pool = pymizu.current_pool()
    return pool.map(square, list(range(n))).collect()


def fail_or_sleep(i, bad, t, marker):
    with open(os.path.join(marker, str(i)), "w"):
        pass
    if i == bad:
        raise ValueError(f"element {i}")
    time.sleep(t)
    return i


def sleep_ident(t):
    time.sleep(t)
    return t


def wait_for_file(marker):
    while not os.path.exists(marker):
        time.sleep(0.001)
    return marker


ECHO_PEER = """
import pymizu
while True:
    x = ch.recv()
    if x is pymizu.CLOSED or x is pymizu.PEER_GONE:
        break
    ch.send(x)
"""


def parked_thread(fn):
    """Spawn a daemon thread calling ``fn()`` and return once the thread
    is at the verb's door — the deterministic stand-in for ``start()``
    plus a sleep, whose budget thread-start latency can exceed on a
    loaded runner. Returns ``(thread, results)``: the call's return
    value or raised exception, appended when it returns."""
    results = []
    at_door = threading.Event()

    def run():
        at_door.set()
        try:
            results.append(fn())
        except Exception as e:
            results.append(e)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    assert at_door.wait(5)
    return th, results


def observe_wakes(loop, monkeypatch):
    calls = []
    real = loop.call_soon_threadsafe

    def observed(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(loop, "call_soon_threadsafe", observed)
    return calls


class DeadlineScript:
    def __init__(self, *checkpoints):
        self.checkpoints = checkpoints
        self.calls = 0

    def at(self, name):
        def expired():
            assert self.calls < len(self.checkpoints), f"extra check: {name}"
            assert name == self.checkpoints[self.calls]
            self.calls += 1
            return self.calls == len(self.checkpoints)

        return expired

    def assert_consumed(self):
        assert self.calls == len(self.checkpoints)


def wait_until(predicate, timeout=5.0, message="condition not met"):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, message
        time.sleep(0.001)


def wait_in_flight(pool, timeout=10.0):
    wait_until(
        lambda: any(w["in_flight"] != -1 for w in pool.dump()["workers"]),
        timeout,
        "worker did not claim a task",
    )


def wait_workers_idle(pool, timeout=10.0):
    wait_until(
        lambda: all(w["in_flight"] == -1 for w in pool.dump()["workers"]),
        timeout,
        "workers did not become idle",
    )


def wait_queued(pool, timeout=10.0):
    wait_until(
        lambda: any(s["queued"] for s in pool.dump()["submitters"]),
        timeout,
        "no task reached the injection queue",
    )


def wait_worker_parked(pool, slot=0, timeout=10.0):
    wait_until(
        lambda: pool.dump()["workers"][slot]["parked"],
        timeout,
        "worker did not park",
    )


def wait_collect_parked(pool, timeout=5.0):
    wait_until(
        lambda: pool.dump()["local"]["collect_parks"] > 0,
        timeout,
        "collect did not park",
    )


def assert_map_region_unlinked(name):
    if os.name == "nt":
        return
    try:
        _pymizu._map_open(name)
    except pymizu.ShmError as e:
        assert "cannot open map region" in str(e)
    else:
        raise AssertionError("map region still resolves")


def wait_guard_held(poll, timeout=5.0):
    """Poll ``poll()`` until it raises pymizu.ConcurrentUseError: proof a
    verb on another thread has entered and holds the side's guard — the
    deterministic follow-up to ``parked_thread()`` where a sleep would
    only guess that the verb had started. ``poll`` must be a guarded
    verb with no side effects while the guard is free (a zero-timeout
    poll such as ``h.recv(0)``)."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            poll()
        except pymizu.ConcurrentUseError:
            return
        assert time.monotonic() < deadline, (
            "the parked verb never took the guard"
        )
        time.sleep(0.001)


def takes_timeout(*, timeout=None):
    """A callable with its own ``timeout=`` kwarg: it collides with the
    submit keyword, so it must ride in via functools.partial."""
    return timeout


def warn_then(x):
    """A warning passes through: it never fails the task."""
    import warnings

    warnings.warn(f"warn for {x}", stacklevel=2)
    return x * 2


def scale_add(x, *, scale=1, add=0):
    return x * scale + add


def np_scalar_double(v):
    return float(v) * 2


def np_f64(v):
    """An np.float64 scalar result (a typed map-result leaf, np 1)."""
    return np.float64(v) * 2


def np_i64(v):
    return np.int64(v) * 2


def np_i32(v):
    return np.int32(v) * 2


def np_u8(v):
    return np.uint8(v) * 2


def np_c128(v):
    return np.complex128(v) * 2


def np_pair(v):
    """The winsum shape: a tuple of two np.float64 scalars (shape 1)."""
    s = np.float64(v)
    return (s, s * 2)


def np_list_pair(v):
    """A list of two np.float64 scalars (shape 2)."""
    s = np.float64(v)
    return [s, s * 2]


def py_pair(v):
    """A tuple of two Python floats (np 0, shape 1)."""
    s = float(v)
    return (s, s * 2)


def mixed_type(v):
    """A type that changes mid-batch: the pickled map-result leaf."""
    return float(v) if v % 2 == 0 else str(v)


def none_result(v):
    """A None result (the pickled leaf: None has no typed class)."""
    return None


def is_even(v):
    """A bool result (the pickled leaf: bool is not in the wire subset)."""
    return v % 2 == 0


def fanout_with_thread(n, interval=0.005):
    """Fan out while a background thread runs in the worker: its beats must
    keep advancing through the nested-collect waits (the park hook drops
    the GIL around each bounded sleep)."""
    beats = []
    stop = threading.Event()

    def beat():
        while not stop.is_set():
            beats.append(time.monotonic())
            time.sleep(interval)

    t = threading.Thread(target=beat)
    t.start()
    try:
        out = fanout(n)
    finally:
        stop.set()
        t.join()
    return out, len(beats)


class StrSubclass(str):
    """A str subclass: staging must keep its pickle semantics (the exact-type
    checks route it past STR1 and the codec)."""


class BytesSubclass(bytes):
    """A bytes subclass: same pickle-semantics rule as StrSubclass."""


class ArraySubclass(array.array):
    """An array.array subclass: the raw buffer tier is exact-type only,
    so the subclass keeps its pickle semantics."""


if np is not None:

    class _UnhashableMeta(type):
        __hash__ = None

    class UnhashableScalar(np.float64, metaclass=_UnhashableMeta):
        """A numpy scalar subtype whose metaclass breaks __hash__: the
        known-scalar set probe in the buffer gate errors and declines."""


if np is not None:

    class CarryArray(np.ndarray):
        """An ndarray subclass carrying an attribute through pickle (the
        canonical subclass recipe): the raw buffer tier would stage the
        base buffer only, losing the class itself."""

        def __new__(cls, data, tag=None):
            obj = np.asarray(data).view(cls)
            obj.tag = tag
            return obj

        def __array_finalize__(self, obj):
            self.tag = getattr(obj, "tag", None)

        def __reduce__(self):
            func, args, state = super().__reduce__()
            return func, args, state + (self.__dict__,)

        def __setstate__(self, state):
            self.__dict__.update(state[-1])
            super().__setstate__(state[:-1])


def echo(*a, **k):
    return a, k


def large_args_integrity(b, s):
    """Large by-value arguments' arrival integrity (the task-frame spill)."""
    return len(b), sum(b), b[:8], b[-8:], len(s), s[:8], s[-8:]


def is_readonly(a):
    """True when the argument arrived as a read-only zero-copy view."""
    return not a.flags.writeable


def sum_mixed(xs):
    """A flat container with a buffer leaf: an array and a scalar."""
    return float(xs[0].sum()) + xs[1]


def sum_pair(xs):
    """Two buffer leaves in one flat container: both sums."""
    return float(xs[0].sum() + xs[1].sum())


def sum_pair_flaky(xs):
    """A buffer leaf and a BufferFailAfterFirst in one flat container."""
    return float(xs[0].sum() + xs[1].a.sum())


def sum_dict(d):
    """Two buffer leaves in a dict container: both sums."""
    return float(d["a"].sum() + d["b"].sum())


def sum_list(xs):
    """A list of array leaves: the sums, in one task."""
    return float(sum(x.sum() for x in xs))


def gen_result(i):
    """A generator result past element 0: its batch cannot publish."""
    return 0 if i == 0 else (x for x in [])


def mul_add(a, b, c=0):
    """A multi-positional-arg callable (starmap tests)."""
    return a * b + c


def pair_up(v):
    """A length-2 float64 result per element (template maps, m = 2)."""
    import numpy as np

    return np.array([v, v * 2], dtype=np.float64)


def pair_up_i64(v):
    """A length-2 int64 result per element (template maps, m = 2)."""
    import numpy as np

    return np.array([v, v * 2], dtype=np.int64)


def scalar_double(v):
    """A plain Python scalar per element (template maps, m = 1)."""
    return float(v) * 2


def scalar_cplx(v):
    """A plain complex scalar per element (template maps, m = 1)."""
    return complex(v, v)


def na_int(v):
    """The int32 NA sentinel for multiples of 3 (template maps)."""
    return -(2**31) if v % 3 == 0 else v


def na_int64(v):
    """The int64 NA sentinel for multiples of 3 (template maps)."""
    return -(2**63) if v % 3 == 0 else v


def na_real(v):
    """The REAL NA sentinel for multiples of 3 (template maps)."""
    import struct

    return (
        struct.unpack("<d", struct.pack("<Q", 0x7FF00000000007A2))[0]
        if v % 3 == 0
        else float(v)
    )


def bad_template(v):
    """A result that violates the template (wrong length)."""
    return [1.0, 2.0, 3.0]


def huge_int(v):
    """An int past INT64_MAX (int64 template mismatch)."""
    return 1 << 63


def trace_to_file(path):
    """Install a trace hook appending events to a file, on the worker's own
    pool handle (worker-side tracing must be installed from a task)."""
    import pymizu

    def hook(ev, tid):
        with open(path, "a") as f:
            f.write(f"{ev} {tid}\n")

    pymizu.current_pool().trace(hook)
    return True


def frame_unpickle(payload):
    """A Frame result for pool tests: Frames are not constructible
    directly, so the worker rebuilds one through its pickle form."""
    import pickle

    return pickle.loads(payload)


def frames_report(*frames):
    """Per Frame argument: the arrival verdict — the backing form
    ('_ShmView' when region-backed, 'list' for materialized strings) and
    the head values, nulls included."""
    out = []
    for f in frames:
        d = f.to_dict()
        backing = {
            k: "list" if isinstance(v, list) else type(v.base).__name__
            for k, v in d.items()
        }
        head = {
            k: v[:3] if isinstance(v, list) else v[:3].tolist()
            for k, v in d.items()
        }
        out.append((backing, head))
    return out


def make_frame(n):
    """A Frame built on the worker, past the zero-copy floor for a large
    n: the submitter collects it region-backed."""
    from pymizu._pymizu import _frame_rebuild

    return _frame_rebuild(
        ["i", "x"],
        [("i", list(range(n))), ("g", [k * 0.5 for k in range(n)])],
        None,
    )


def col_report(c):
    """A frame map element's arrival form: the backing ('_ShmView' for a
    view of the shared pages, 'list' for materialized strings), whether it
    is writable, its dtype, and the values with a missing float as None."""
    if isinstance(c, list):
        return ("list", None, None, c)
    if isinstance(c, memoryview):
        return ("memoryview", not c.readonly, c.format, c.tolist())
    if type(c).__name__ == "_ShmView":
        return ("_ShmView", False, None, memoryview(c).tolist())
    vals = c.astype(str).tolist() if c.dtype.kind in "Mm" else c.tolist()
    vals = [None if isinstance(v, float) and v != v else v for v in vals]
    return (type(c.base).__name__, bool(c.flags.writeable), str(c.dtype), vals)


def col_len(c):
    return len(c)


def col_sum(c):
    return float(sum(memoryview(c)))


def col_sleep(c, t):
    time.sleep(t)
    return len(c)


def col_rand(c):
    """A frame map element's seeded draw beside its length."""
    return len(c), random.random()


def col_fail_first(c, bad):
    """Fail on the column whose first value is `bad`."""
    if c[0] == bad:
        raise ValueError(f"column starting {bad}")
    return len(c)


def col_write(c):
    """Try to write into a frame map element: the error type's name, or
    None when the write landed (a private copy)."""
    try:
        c[0] = 0
    except (ValueError, TypeError) as e:
        return type(e).__name__
    return None


def col_ctx_gets(c):
    """Per cached map context on this worker: whether it holds no element
    accessor (a native frame map's must not)."""
    from pymizu import _map

    return [ctx.get is None for ctx in _map._ctx_cache.values()]


def trace_frame_cols(path):
    """Record every frame-column build in this process, one index a line,
    in a file of its own: run by a test launcher ahead of the worker loop.
    Concurrent appends to one shared file lose lines on Windows."""
    from pymizu import _map

    inner = _map._FrameCols.__getitem__
    own = f"{path}.{os.getpid()}"

    def traced(self, i):
        with open(own, "a") as f:
            f.write(f"{i}\n")
        return inner(self, i)

    _map._FrameCols.__getitem__ = traced


def frame_and_buffer(f, a):
    """A Frame and a buffer argument's arrival forms, with the buffer's
    sum (the one-checkout budget: both copy on the pickle fallback)."""
    return frames_report(f)[0], not a.flags.writeable, float(a.sum())


def mizt_layout(code, bits, home, shape, strides, data):
    """One MIZT layout, encoded independently of the writer under test:
    DLPack dtype code and bits, the home byte, element strides, and the
    strided data span."""
    ndim = len(shape)
    header = struct.pack(
        "<IBBHiiII8xqB23x",
        0x4D495A54,
        code,
        bits,
        1,
        1,
        0,
        ndim,
        0,
        len(data),
        home,
    )
    arrays = struct.pack(f"<{2 * ndim}q", *shape, *strides)
    pad = -(len(header) + len(arrays)) % 64
    return header + arrays + bytes(pad) + data


def tensor_report(*xs, **kw):
    """Each tensor argument's arrival form: type name, dtype, shape, and
    element sum."""

    def one(x):
        return [type(x).__name__, str(x.dtype), list(x.shape), float(x.sum())]

    return [one(x) for x in xs] + [one(kw[k]) for k in sorted(kw)]


def tensor_refs(*xs, **kw):
    """The identifier each argument would re-send under, None for a copy.
    A list or tuple argument reports per element."""
    flat = []
    for x in [*xs, *(kw[k] for k in sorted(kw))]:
        flat.extend(x if isinstance(x, (list, tuple)) else [x])
    return [_pymizu._tensor_ref(x) for x in flat]


def tensor_keep(x, box=[]):  # noqa: B006
    """Hold the argument in the worker and report its identifier."""
    box.append(x)
    return _pymizu._tensor_ref(x)


def tensor_drop():
    """Release what tensor_keep holds."""
    tensor_keep.__defaults__[0].clear()
    gc.collect()
    return _pymizu._tensor_live()


def torch_arange(n, dtype="float32"):
    import torch

    return torch.arange(n, dtype=getattr(torch, dtype))


def torch_dict(n):
    import torch

    return {"a": torch.arange(n, dtype=torch.float32), "n": n}


def torch_in_modules():
    return "torch" in sys.modules


def dump_count():
    return _pymizu._pickle_dump_count()


def add_one_in_place(x):
    x += 1
    return float(x.sum())


def backward_frees(x):
    """Run autograd over a received tensor and drop it from the engine's
    own thread pool."""
    import torch

    w = torch.ones_like(x, requires_grad=True)
    loss = (w * x).sum()
    del x
    loss.backward()
    return float(w.grad.sum())


def chan_pair(slot_size=256):
    """An in-process channel pair (host, peer) as facade Channels."""
    from pymizu import _pymizu

    h = _pymizu._channel_new(64, slot_size, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(h.token)
    p.ready_set()
    assert h.ready_wait(5)
    return pymizu.Channel._wrap(h), pymizu.Channel._wrap(p)


def foreign_pair(caps=0):
    """An in-process channel whose host end stages interop: the attach
    side reports (R, caps) as its identity word, so the host reads a
    foreign peer word at ready_wait. The reverse direction stays
    same-language (the attach side reads the host's Python word)."""
    h = _pymizu._channel_new(64, FOREIGN_SLOT, FOREIGN_ARENA, False, b"")
    p, _ = _pymizu._channel_attach(h.token, _ident=(_pymizu.MIZU_LANG_R, caps))
    p.ready_set()
    assert h.ready_wait(10)
    return h, p


# --- a hand-rolled Arrow capsule stream (ctypes, no pyarrow) -----------------
#
# The C Data Interface structs and callbacks in plain ctypes: builds a
# producer for Frame.from_arrow's success-path cases in test_no_numpy's
# shim, where pyarrow cannot import, and (fail=) a failing producer. The
# Python release callbacks are success-path only, safe while no exception
# is in flight; a failing producer's releases are NULL.

_RELEASE = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_GET_SCHEMA = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_GET_NEXT = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
# c_void_p, not c_char_p: a bytes return warns "memory leak in callback
# function" (the char* points into a conversion buffer ctypes drops)
_GET_LAST_ERROR = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)


class _ArrowSchema(ctypes.Structure):
    pass


_ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(_ArrowSchema))),
    ("dictionary", ctypes.POINTER(_ArrowSchema)),
    ("release", _RELEASE),
    ("private_data", ctypes.c_void_p),
]


class _ArrowArray(ctypes.Structure):
    pass


_ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(_ArrowArray))),
    ("dictionary", ctypes.POINTER(_ArrowArray)),
    ("release", _RELEASE),
    ("private_data", ctypes.c_void_p),
]


class _ArrowArrayStream(ctypes.Structure):
    _fields_ = [
        ("get_schema", _GET_SCHEMA),
        ("get_next", _GET_NEXT),
        ("get_last_error", _GET_LAST_ERROR),
        ("release", _RELEASE),
        ("private_data", ctypes.c_void_p),
    ]


class RawArrowStream:
    """A minimal __arrow_c_stream__ producer over ctypes.

    columns: (format, name, batches) triples; a batch is a (values, valid)
    pair — values a list of numbers for "i" / "g" / "tss:" or an
    (offsets, bytes) pair for "u", valid a list of 0/1 per row (None: all
    valid). released_batches / released_stream count the release callbacks.
    """

    def __init__(self, columns, *, fail=None):
        """fail: None, or "schema" (get_schema errors with a message),
        "schema_silent" (get_schema errors, get_last_error NULL), or
        "bad_schema" (get_schema serves a NULL-format schema)."""
        self.released_batches = 0
        self.released_stream = 0
        self._served = 0
        self._fail = fail
        self._keep = []
        ncols = len(columns)
        nbatches = len(columns[0][2])
        # the schema: a struct root over one child per column
        child_schemas = []
        self._schema_children = (ctypes.POINTER(_ArrowSchema) * ncols)()
        for i, (fmt, name, _) in enumerate(columns):
            fmt = fmt.encode() if isinstance(fmt, str) else fmt
            name = name.encode() if isinstance(name, str) else name
            s = _ArrowSchema()
            s.format = fmt
            s.name = name
            s.flags = 2
            s.n_children = 0
            s.release = _RELEASE(self._on_schema_release)
            child_schemas.append(s)
            self._schema_children[i] = ctypes.pointer(s)
            self._keep.extend([fmt, name, s.release])
        self._keep.append(child_schemas)
        # the batches: a struct root per batch over pre-built column arrays
        self._batches = []
        for b in range(nbatches):
            children = []
            child_ptrs = (ctypes.POINTER(_ArrowArray) * ncols)()
            for i, (fmt, _, col_batches) in enumerate(columns):
                values, valid = col_batches[b]
                a = _ArrowArray()
                if fmt == "u":
                    offsets, data = values
                    n = len(offsets) - 1
                    offs = (ctypes.c_int32 * len(offsets))(*offsets)
                    dat = (ctypes.c_char * len(data)).from_buffer_copy(data)
                    vaddr = self._bitmap(n, valid)
                    bufs = (ctypes.c_void_p * 3)(
                        vaddr, ctypes.addressof(offs), ctypes.addressof(dat)
                    )
                    a.length = n
                    a.n_buffers = 3
                    self._keep.extend([offs, dat])
                else:
                    ctype = {
                        "i": ctypes.c_int32,
                        "l": ctypes.c_int64,
                        "L": ctypes.c_uint64,
                        "g": ctypes.c_double,
                        "tss:": ctypes.c_int64,
                    }[fmt]
                    n = len(values)
                    vals = (ctype * n)(*values)
                    vaddr = self._bitmap(n, valid)
                    bufs = (ctypes.c_void_p * 2)(vaddr, ctypes.addressof(vals))
                    a.length = n
                    a.n_buffers = 2
                    self._keep.append(vals)
                a.null_count = 0 if valid is None else valid.count(0)
                a.offset = 0
                a.buffers = bufs
                a.n_children = 0
                a.release = _RELEASE(lambda ptr: None)
                children.append(a)
                child_ptrs[i] = ctypes.pointer(a)
                self._keep.extend([bufs, a.release])
            root = _ArrowArray()
            root.length = children[0].length
            root.null_count = 0
            root.offset = 0
            root.n_buffers = 1
            root_buf = (ctypes.c_void_p * 1)(None)
            root.buffers = root_buf
            root.n_children = ncols
            root.children = child_ptrs
            root_cb = _RELEASE(self._on_batch_release)
            root.release = root_cb
            self._batches.append(
                (root, children, child_ptrs, root_buf, root_cb)
            )
            self._keep.extend(children)
            self._keep.extend([child_ptrs, root_buf, root_cb])
        self._err_buf = (
            None
            if fail in (None, "schema_silent")
            else ctypes.create_string_buffer(b"boom")
        )
        self._schema_cb = _GET_SCHEMA(self._get_schema)
        self._next_cb = _GET_NEXT(self._get_next)
        self._error_cb = _GET_LAST_ERROR(self._get_last_error)
        # a failing producer's releases are NULL: a Python callback would
        # run with the decline in flight (the SystemError clobbers it)
        self._release_cb = (
            _RELEASE()
            if fail is not None
            else _RELEASE(self._on_stream_release)
        )
        self._stream = _ArrowArrayStream()
        self._stream.get_schema = self._schema_cb
        self._stream.get_next = self._next_cb
        self._stream.get_last_error = self._error_cb
        self._stream.release = self._release_cb
        new_capsule = ctypes.pythonapi.PyCapsule_New
        new_capsule.restype = ctypes.py_object
        new_capsule.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
        ]
        self._capsule = new_capsule(
            ctypes.addressof(self._stream), b"arrow_array_stream", None
        )

    def _bitmap(self, n, valid):
        """A validity bitmap buffer's address (None when all valid)."""
        if valid is None:
            return None
        bm = (ctypes.c_uint8 * ((n + 7) // 8))()
        for k in range(n):
            if valid[k]:
                bm[k >> 3] |= 1 << (k & 7)
        self._keep.append(bm)
        return ctypes.addressof(bm)

    def _on_schema_release(self, ptr):
        pass

    def _on_batch_release(self, ptr):
        self.released_batches += 1

    def _on_stream_release(self, ptr):
        self.released_stream += 1

    def _get_schema(self, st, out):
        if self._fail in ("schema", "schema_silent"):
            return 1
        s = _ArrowSchema.from_address(out)
        s.format = None if self._fail == "bad_schema" else b"+s"
        s.name = b""
        s.flags = 0
        s.n_children = len(self._schema_children)
        s.children = self._schema_children
        s.release = (
            _RELEASE()
            if self._fail is not None
            else _RELEASE(self._on_schema_release)
        )
        self._keep.append(s.release)
        return 0

    def _get_next(self, st, out):
        idx = self._served
        self._served += 1
        a = _ArrowArray.from_address(out)
        if idx >= len(self._batches):
            a.release = _RELEASE()
            return 0
        root = self._batches[idx][0]
        for field, _ in _ArrowArray._fields_:
            setattr(a, field, getattr(root, field))
        return 0

    def _get_last_error(self, st):
        if self._err_buf is None:
            return None
        return ctypes.addressof(self._err_buf)

    def __arrow_c_stream__(self):
        return self._capsule


def fail_indexed():
    """A map-style error envelope: the worker reads the element index off
    `_pymizu_map_index` as the outcome tuple's fourth element."""
    e = ValueError("indexed failure")
    e._pymizu_map_index = 7
    raise e
