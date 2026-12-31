"""Channel tests: echo round-trips, batching, spill, and the sentinel
discipline, over real spawned peers (``python -m pymizu.child``)."""

import gc
import os
import pickle
import re
import shutil
import signal
import subprocess
import sys
import threading

import pytest
from tests.helpers import (
    CHURN_FALLBACK,
    ECHO_PEER,
    INT_BOUNDARY_VALUES,
    PAST_INT64_VALUES,
    ArraySubclass,
    BytesSubclass,
    ReduceAndSleep,
    StrSubclass,
    UnprintableError,
    chan_pair,
    err_detail_budget,
    parked_thread,
    wait_guard_held,
)

import pymizu

BATCH_PEER = """
import pymizu
while True:
    xs = ch.recv_batch(16)
    if xs is pymizu.CLOSED or xs is pymizu.PEER_GONE:
        break
    ch.send_batch(xs)
"""


@pytest.fixture
def echo():
    ch = pymizu.Channel.create(ECHO_PEER)
    yield ch
    ch.close()


def test_version():
    import importlib.metadata

    assert pymizu.__version__ == importlib.metadata.version("pymizu")
    assert pymizu._abi_version() == 2


def test_echo_roundtrip(echo):
    payloads = [
        None,
        True,
        42,
        3.14,
        "hello",
        "héllo",
        [1, "a", None],
        {"k": (1, 2)},
        list(range(100000)),  # past the inline budget: ARENA / SHM_RAW
    ]
    for x in payloads:
        assert echo.send(x) is None
        assert echo.recv(timeout=5) == x


def test_send_return_contract(echo):
    assert echo.send(1) is None
    assert echo.recv(timeout=5) == 1
    ch = pymizu.Channel.create("pass")
    try:
        assert ch.recv(timeout=5) is pymizu.CLOSED
        assert ch.send(1) is pymizu.CLOSED
    finally:
        ch.close()


def test_codec_roundtrip(echo):
    codec_cap = pymizu._pymizu.PYMIZU_CODEC_CAP
    payloads = [
        True,
        False,
        0,
        -1,
        *INT_BOUNDARY_VALUES,
        3.14,
        -0.0,
        float("inf"),
        "",
        "hello",
        "héllo ☃",
        [],
        (),
        {},
        [1, -2, 3],
        list(INT_BOUNDARY_VALUES),
        (True, 1, 2.5, "x", b"y"),
        ["a"] * codec_cap,  # at the container cap
        {"k": 1, 2: "v", 3.5: (b"z",)[0]},
        [None, 1],
        [1, [2]],
        {"k": {"v": 1}},
        list(range(1000)),  # codec stream past the inline budget
    ]
    for x in payloads:
        assert echo.send(x) is None
        out = echo.recv(timeout=5)
        assert out == x
        assert type(out) is type(x)


def test_str1_roundtrip(echo):
    # Python str stages as STR1 within the inline budget (UTF-8 payload,
    # cetype aux) — the mirror of R's length-1 string tier; "x" * 4096 is
    # past the budget and rides the codec
    for x in ["", "hello", "héllo ☃", "x" * 4096]:
        assert echo.send(x) is None
        out = echo.recv(timeout=5)
        assert out == x
        assert type(out) is str


def test_str_fallbacks(echo):
    # past the inline budget a str rides the codec; a str subclass keeps
    # its pickle semantics (importable from tests.helpers: stock pickle
    # sends it by reference, and the echo peer must import it too)
    big = "abc123 ☃" * 5000  # ~45 KB, past the inline budget
    assert echo.send(big) is None
    assert echo.recv(timeout=5) == big
    sub = StrSubclass("subclass")
    assert echo.send(sub) is None
    out = echo.recv(timeout=5)
    assert out == sub
    assert type(out) is StrSubclass


def test_codec_fallback(echo):
    payloads = [
        None,
        *PAST_INT64_VALUES,
        list(range(pymizu._pymizu.PYMIZU_CODEC_CAP + 1)),
        "\ud800",  # lone surrogate: no UTF-8 encoding
    ]
    for x in payloads:
        assert echo.send(x) is None
        assert echo.recv(timeout=5) == x


@pytest.mark.parametrize(
    "n",
    [3, pymizu._pymizu.MIZU_ZC_FLOOR_RAW + 1],
    ids=["small", "large"],
)
def test_bytearray_roundtrip_stays_exact(echo, n):
    value = bytearray(i % 251 for i in range(n))
    assert echo.send(value) is None
    out = echo.recv(timeout=10)
    assert type(out) is bytearray
    assert out == value
    assert not memoryview(out).readonly
    out[0] ^= 0xFF
    assert out != value


@pytest.mark.parametrize(
    ("n", "stream_size"), [(221, 240), (222, 241)], ids=["inline", "reserve"]
)
def test_pickle_inline_reservation_boundary(n, stream_size):
    h, p = chan_pair()
    value = {b"x" * n}
    assert len(pickle.dumps(value, protocol=5)) == stream_size
    try:
        assert h.send(value) is None
        assert p.recv(timeout=5) == value
    finally:
        p.destroy()
        h.destroy()


def test_codec_nested_roundtrip(echo):
    deep = cur = []
    for _ in range(100):
        cur.append([])
        cur = cur[0]
    cur.append("bottom")
    payloads = [
        {"k": [1, {"n": (2.5, b"z")}]},
        [[], {}, ()],
        deep,
    ]
    for x in payloads:
        assert echo.send(x) is None
        out = echo.recv(timeout=5)
        assert out == x
        assert type(out) is type(x)


def test_codec_nested_fallback(echo):
    # an over-cap inner container declines the codec: the tree rides pickle
    x = [[0] * (pymizu._pymizu.PYMIZU_CODEC_CAP + 1)]
    assert echo.send(x) is None
    assert echo.recv(timeout=5) == x
    # a cyclic graph declines at the first revisit: pickle, the cycle intact
    y = []
    y.append(y)
    assert echo.send(y) is None
    out = echo.recv(timeout=5)
    assert out[0] is out


def test_codec_nested_aliasing(echo):
    # a container referenced twice declines the codec: pickle keeps the
    # sharing
    for x in ([1, 2], {"k": 1}, ([1],)):
        assert echo.send([x, x]) is None
        out = echo.recv(timeout=5)
        assert out == [x, x]
        assert out[0] is out[1]
    # past the alias guard's inline table
    alias_n = 2 * pymizu._pymizu.PYMIZU_CODEC_SEEN_INLINE + 8
    xs = [[i] for i in range(alias_n)]
    assert echo.send([xs, {"k": xs}]) is None
    out = echo.recv(timeout=5)
    assert out[0] == xs
    assert out[1]["k"] is out[0]
    # a doubling DAG stays linear
    x = [1]
    for _ in range(40):
        x = [x, x]
    assert echo.send(x) is None
    out = echo.recv(timeout=5)
    assert out[0] is out[1]


def test_bytes_roundtrip(echo):
    data = bytes(range(256)) * 16
    assert echo.send(data) is None
    out = echo.recv(timeout=5)
    # bytes ride the raw tier and arrive as a uint8 array (numpy) or a
    # memoryview copy — width-compatible with RAWSXP by design
    assert bytes(out) == data


def test_send_recv_batch():
    ch = pymizu.Channel.create(BATCH_PEER)
    try:
        xs = list(range(10))
        assert ch.send_batch(xs) == 10
        assert ch.recv_batch(10, timeout=5) == xs
    finally:
        ch.close()


@pytest.mark.parametrize("burst", [False, True], ids=["batch", "burst"])
def test_nonblocking_recv_ring_bounds(burst):
    host, peer = chan_pair()

    def receive(n):
        if burst:
            return host._h._recv_burst(n)
        return host.recv_batch(n, timeout=0)

    try:
        empty = receive(8)
        if burst:
            assert empty == []
        else:
            assert empty is pymizu.TIMEOUT
        for values, n, expected_n in (
            (list(range(3)), 8, 3),
            (list(range(64)), 128, 64),
            (list(range(8)), 3, 3),
        ):
            assert peer.send_batch(values) == len(values)
            assert receive(n) == values[:expected_n]
            if expected_n < len(values):
                assert receive(8) == values[expected_n:]
    finally:
        host.destroy()
        peer.destroy()


@pytest.mark.parametrize("burst", [False, True], ids=["batch", "burst"])
def test_nonblocking_recv_close_drains_data_before_sentinel(burst):
    host, peer = chan_pair()

    def receive(n):
        if burst:
            return host._h._recv_burst(n)
        return host.recv_batch(n, timeout=0)

    try:
        assert peer.send_batch(["a", "b"]) == 2
        peer._close_signal()
        assert receive(8) == ["a", "b"]
        terminal = receive(8)
        if burst:
            assert len(terminal) == 1
            assert terminal[0] is pymizu.CLOSED
        else:
            assert terminal is pymizu.CLOSED
    finally:
        host.destroy()
        peer.destroy()


def test_recv_timeout(echo):
    assert echo.recv(timeout=0.05) is pymizu.TIMEOUT
    assert echo.recv_batch(4, timeout=0.05) is pymizu.TIMEOUT


def test_sentinels():
    for s in (pymizu.FULL, pymizu.TIMEOUT, pymizu.CLOSED, pymizu.PEER_GONE):
        assert pymizu.is_sentinel(s)
        assert type(s) is pymizu.Sentinel
        assert not s
        assert repr(s).startswith("pymizu.")
    assert not pymizu.is_sentinel("timeout")
    assert not pymizu.is_sentinel(None)


def test_channel_iter(echo):
    echo.send_batch([1, 2, 3])
    it = iter(echo)
    assert [next(it) for _ in range(3)] == [1, 2, 3]


def test_channel_iter_until_peer_close():
    # the peer exits after sending; its close drains the ring first
    ch = pymizu.Channel.create("ch.send_batch([1, 2, 3])")
    try:
        assert list(ch) == [1, 2, 3]
    finally:
        ch.close()


def test_send_full():
    ch = pymizu.Channel.create("import time; time.sleep(5)", capacity=2)
    try:
        assert ch.send(1) is None
        assert ch.send(2) is None
        assert ch.send(3) is pymizu.FULL
    finally:
        ch._proc.kill()
        assert ch.close() is True  # rendezvous on the peer's death
        ch._proc.wait()


def test_closed_sentinel():
    ch = pymizu.Channel.create("pass")
    try:
        assert ch.recv(timeout=5) is pymizu.CLOSED
        assert ch.send(1) is pymizu.CLOSED
    finally:
        assert ch.close() is True
    assert ch.close() is True  # idempotent
    with pytest.raises(ValueError):
        ch.send(1)


def test_channel_verb_argument_validation(echo):
    with pytest.raises(ValueError, match="n must be at least 1"):
        echo.recv_batch(0)
    with pytest.raises(TypeError):
        echo.recv_batch("x")
    with pytest.raises(TypeError):
        echo._h.recv(1, 2)
    with pytest.raises(TypeError):
        echo.close("x")
    assert echo.alive() is True
    assert echo._h.close() is True  # no timeout: the C-level default arm
    assert echo.close() is True
    assert echo.alive() is False


@pytest.mark.parametrize("n", [2**31, 2**70])
def test_recv_batch_count_past_int_consumes_nothing(n):
    h, p = chan_pair()
    try:
        h.send("kept")
        with pytest.raises(OverflowError):
            p.recv_batch(n, 0)
        assert p.recv(timeout=5) == "kept"
    finally:
        h.destroy()
        p.destroy()


def test_channel_unknown_keyword_matches_pyarg(echo):
    if sys.version_info >= (3, 13):
        expected = (
            "recv_batch() got an unexpected keyword argument 'timeou'. "
            "Did you mean 'timeout'?"
        )
    else:
        expected = "'timeou' is an invalid keyword argument for recv_batch()"
    with pytest.raises(TypeError) as exc:
        echo._h.recv_batch(timeou=1)
    assert str(exc.value) == expected


def test_send_error_shim():
    # the peer shim's err stream: an unprintable exception still frames
    ch = pymizu.Channel.create("import time; time.sleep(5)")
    try:
        with pytest.raises(TypeError, match="expected an exception instance"):
            ch._send_error(42)
        assert ch._send_error(UnprintableError("x")) is True
        assert ch._send_error(ValueError("x")) is True
    finally:
        ch._proc.kill()
        ch.close()
        ch._proc.wait()


def test_peer_ident_after_destroy():
    # destroy frees the handle context; the accessor must not touch it
    h = pymizu._pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    h.destroy()
    with pytest.raises(pymizu.MizuError, match="closed"):
        h._peer_ident()


def test_attach_missing_region_names_it():
    # a well-formed token whose region is gone: the core's error surfaces
    with pytest.raises(pymizu.MizuError, match="cannot open channel region"):
        pymizu.Channel._attach("0_0")


def test_destroy_defers_to_in_flight_recv():
    # a recv parked in another thread pins the core handle past
    # destroy(); teardown completes when the recv returns
    h = pymizu._pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    th, got = parked_thread(lambda: h.recv(timeout=0.5))
    wait_guard_held(lambda: h.recv(0))  # the recv is in flight
    h.destroy()
    th.join(timeout=5)
    assert got == [pymizu.TIMEOUT]
    with pytest.raises(ValueError, match="channel handle is closed"):
        h.send(None)
    h.destroy()  # idempotent


def test_destroy_defers_to_in_flight_send():
    h, p = chan_pair()
    try:
        started = threading.Event()
        value = ReduceAndSleep(42, started, 0.1)
        th, got = parked_thread(lambda: h.send(value))
        assert started.wait(5)
        h.destroy()
        th.join(timeout=5)
        assert not th.is_alive()
        assert got == [None]
        assert value.reduce_calls == 1
        assert p.recv(timeout=5) == 42
        with pytest.raises(ValueError, match="channel handle is closed"):
            h.send(None)
    finally:
        p.destroy()
        h.destroy()


def test_destroy_racing_close():
    # destroy landing while close is parked in the rendezvous wait: the
    # deferred teardown and close's success must not destroy the handle
    # twice
    for _ in range(50):
        h = pymizu._pymizu._channel_new(64, 1024, 1 << 16, False, b"")
        p, _ = pymizu._pymizu._channel_attach(h.token)
        th, _ = parked_thread(lambda h=h: h.close(timeout=5))
        p.close_signal()
        h.destroy()
        th.join(timeout=5)
        assert not th.is_alive()
        p.destroy()


def test_destroy_defers_to_in_flight_ready_wait():
    h = pymizu._pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    th, got = parked_thread(lambda: h.ready_wait(0.5))
    wait_guard_held(lambda: h.recv(0))
    h.destroy()
    th.join(timeout=5)
    assert got == [False]
    with pytest.raises(ValueError, match="channel handle is closed"):
        h.send(None)
    h.destroy()


def test_destroy_breaks_indefinite_recv():
    # an indefinite recv slices into bounded waits: a destroy on another
    # thread breaks it out as CLOSED, and the teardown runs promptly
    h = pymizu._pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = pymizu._pymizu._channel_attach(h.token)
    th, got = parked_thread(h.recv)
    wait_guard_held(lambda: h.recv(0))
    h.destroy()
    th.join(timeout=5)
    assert got == [pymizu.CLOSED]
    assert p.send(1) is pymizu.CLOSED  # the teardown ran: the peer sees it
    p.destroy()


def test_destroy_breaks_indefinite_ready_wait():
    h = pymizu._pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    th, got = parked_thread(lambda: h.ready_wait(None))
    wait_guard_held(lambda: h.recv(0))
    h.destroy()
    th.join(timeout=5)
    assert got == [False]
    h.destroy()


def test_destroy_breaks_indefinite_close():
    # a close parked in the rendezvous breaks out False on destroy; the
    # teardown still completes the close for the peer
    h = pymizu._pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = pymizu._pymizu._channel_attach(h.token)
    th, got = parked_thread(lambda: h.close(None))
    wait_guard_held(lambda: h.recv(0))
    h.destroy()
    th.join(timeout=5)
    assert got == [False]
    assert p.send(1) is pymizu.CLOSED
    p.destroy()


def test_destroy_breaks_indefinite_recv_batch():
    # an indefinite recv_batch slices like recv: the wait covers only the
    # first message, so a destroy breaks it out as CLOSED
    h = pymizu._pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = pymizu._pymizu._channel_attach(h.token)
    th, got = parked_thread(lambda: h.recv_batch(4))
    wait_guard_held(lambda: h.recv(0))
    h.destroy()
    th.join(timeout=5)
    assert got == [pymizu.CLOSED]
    assert p.send(1) is pymizu.CLOSED
    p.destroy()


def test_channel_repr():
    ch = pymizu.Channel.create(ECHO_PEER)
    try:
        assert re.fullmatch(
            r"<pymizu\.Channel [0-9a-f]+_[0-9a-f]+>", repr(ch._h)
        )
        ch.destroy()
        assert repr(ch._h) == "<pymizu.Channel (closed)>"
    finally:
        ch.destroy()


def test_c_attach_validation():
    from pymizu import _pymizu

    with pytest.raises(ValueError, match="malformed join token"):
        _pymizu._channel_attach("not-a-token")
    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    try:
        for bad in ("x", (1,), (256, 0), (-1, 0)):
            with pytest.raises(ValueError, match="_ident must be"):
                _pymizu._channel_attach(h.token, _ident=bad)
        with pytest.raises(TypeError):
            _pymizu._channel_attach(h.token, _ident=("a", 0))
    finally:
        h.destroy()


def test_c_attach_unknown_token():
    from pymizu import _pymizu

    with pytest.raises(pymizu.MizuError):
        _pymizu._channel_attach("0_1")
    with pytest.raises(TypeError):
        _pymizu._channel_attach()


def test_close_bad_timeout_type():
    from pymizu import _pymizu

    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    try:
        with pytest.raises(TypeError):
            h.close("soon")
        with pytest.raises(TypeError):
            h.close(1, 2)
    finally:
        h.destroy()


@pytest.mark.skipif(os.name == "nt", reason="RLIMIT_NOFILE is Unix-only")
def test_send_spill_region_failure_raises():
    # fd starvation fails the spill region create: the verb surfaces the
    # handle's error, and the channel stays usable once it lifts
    resource = pytest.importorskip("resource")
    np = pytest.importorskip("numpy")
    import fcntl

    from pymizu import _pymizu

    def open_fds():
        n = 0
        for fd in range(256):
            try:
                fcntl.fcntl(fd, fcntl.F_GETFD)
                n += 1
            except OSError:
                pass
        return n

    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(h.token)
    try:
        p.ready_set()
        assert h.ready_wait(10)
        big = np.arange(200_000, dtype=np.float64)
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
            with pytest.raises(pymizu.MizuError):
                h.send(big)
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        assert h.send(big) is None
        assert np.array_equal(np.asarray(p.recv(10)), big)
    finally:
        p.destroy()
        h.destroy()


def test_unhashable_scalar_subclass_declines_the_buffer_gate():
    # a numpy scalar subtype whose metaclass breaks __hash__: the known-
    # scalar set probe errors, clears, and declines the rejection — the
    # value still crosses the codec's numpy row as the base scalar
    np = pytest.importorskip("numpy")
    from tests.helpers import UnhashableScalar

    from pymizu import _pymizu

    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(h.token)
    try:
        p.ready_set()
        assert h.ready_wait(10)
        assert h.send(UnhashableScalar(1.5)) is None
        back = p.recv(10)
        assert type(back) is np.float64
        assert back == 1.5
    finally:
        p.destroy()
        h.destroy()


def test_view_behind_hop_cap_re_sends_by_value():
    # a .base chain past PYMIZU_REF_HOPS declines the REF probe; the buffer
    # crosses by value
    np = pytest.importorskip("numpy")
    from pymizu import _pymizu

    class Link:
        def __init__(self, base):
            self.base = base

        def __buffer__(self, flags):
            return memoryview(self.base)

        def __release_buffer__(self, view):
            view.release()

    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    p, _ = _pymizu._channel_attach(h.token)
    try:
        p.ready_set()
        assert h.ready_wait(10)
        a = np.arange(200_000, dtype=np.float64)
        assert h.send(a) is None
        view = p.recv(10)
        link = view
        for _ in range(_pymizu.PYMIZU_REF_HOPS + 1):
            link = Link(link)
        assert p.send(link) is None
        back = h.recv(10)
        assert isinstance(back, np.ndarray)
        assert np.array_equal(back, a)
    finally:
        p.destroy()
        h.destroy()


def test_peer_gone():
    ch = pymizu.Channel.create("import os; os._exit(0)")
    try:
        assert ch.recv(timeout=5) is pymizu.PEER_GONE
        assert ch.recv(timeout=5) is pymizu.PEER_GONE  # sticky
        assert not ch.alive()
    finally:
        ch.close()


def test_startup_error():
    def launcher(token):
        return subprocess.Popen([sys.executable, "-c", "pass"])

    with pytest.raises(pymizu.StartupError):
        pymizu.Channel.create("pass", startup_timeout=1.0, launcher=launcher)


def test_raising_launcher_destroys_the_channel():
    tokens = []

    def launcher(token):
        tokens.append(token)
        raise RuntimeError("boom")

    exc = None
    try:
        pymizu.Channel.create("pass", launcher=launcher)
    except RuntimeError as e:
        exc = e
    assert exc is not None
    # the caught exception's traceback pins create()'s frame (and the
    # handle with it): the destroy must already have run, not ride the
    # handle's finalizer
    with pytest.raises(pymizu.MizuError):
        pymizu.Channel._attach(tokens[0])


def test_info(echo):
    info = echo.info()
    assert info["side"] == "host"
    assert info["capacity"] == 16384
    assert info["slot_size"] == 256
    assert info["inline_max"] == 240
    assert info["ready"] == 1


def test_validation():
    with pytest.raises(ValueError):
        pymizu.Channel.create("pass", capacity=3)
    with pytest.raises(ValueError):
        pymizu.Channel.create("pass", slot_size=100)
    with pytest.raises(ValueError):
        pymizu.Channel.create("pass", arena_size=100)
    with pytest.raises(TypeError):
        pymizu.Channel.create("")
    with pytest.raises(TypeError):
        pymizu._pymizu._channel_new(8, 64, 0)  # missing spin/drop


@pytest.mark.skipif(os.name == "nt", reason="no fork on Windows")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_fork_guard(echo):
    pid = os.fork()
    if pid == 0:
        # the child's copy of the handle must refuse every verb
        try:
            echo.send(1)
        except Exception:
            os._exit(0)
        os._exit(1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert echo.send(1) is None  # the parent's handle is unaffected
    assert echo.recv(timeout=5) == 1


@pytest.mark.skipif(os.name == "nt", reason="no fork on Windows")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_fork_child_dealloc():
    ch = pymizu.Channel.create(ECHO_PEER)
    try:
        pid = os.fork()
        if pid == 0:
            # the child's dealloc abandons only its own copies
            del ch
            gc.collect()
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert ch.send(1) is None
        assert ch.recv(timeout=5) == 1
    finally:
        ch.close()


@pytest.mark.skipif(os.name == "nt", reason="no fork on Windows")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_fork_child_destroy():
    ch = pymizu.Channel.create(ECHO_PEER)
    hits = getattr(pymizu._pymizu, "_test_fail_hits", None)
    before = hits("channel-abandon") if hits is not None else 0
    try:
        pid = os.fork()
        if pid == 0:
            # the child's destroy releases only its process-local copies
            ch.destroy()
            if hits is not None and hits("channel-abandon") != before + 1:
                os._exit(2)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert ch.send(1) is None
        assert ch.recv(timeout=5) == 1
    finally:
        ch.close()


@pytest.mark.skipif(os.name == "nt", reason="no fork on Windows")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_fork_child_close():
    ch = pymizu.Channel.create(ECHO_PEER)
    hits = getattr(pymizu._pymizu, "_test_fail_hits", None)
    before = hits("channel-abandon") if hits is not None else 0
    try:
        pid = os.fork()
        if pid == 0:
            if ch.close() is not True:
                os._exit(1)
            if hits is not None and hits("channel-abandon") != before + 1:
                os._exit(2)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert ch.send(1) is None
        assert ch.recv(timeout=5) == 1
    finally:
        ch.close()


@pytest.mark.skipif(os.name == "nt", reason="SIGINT differs on Windows")
def test_recv_interrupt():
    ch = pymizu.Channel.create("import time; time.sleep(30)")
    timer = threading.Timer(0.3, lambda: signal.raise_signal(signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            ch.recv()
    finally:
        timer.cancel()
        ch._proc.kill()
        ch.close()
        ch._proc.wait()


# -- numpy (the raw tiers) ----------------------------------------------------

np = pytest.importorskip("numpy", reason="numpy not installed")

from tests.helpers import CarryArray  # noqa: E402


@pytest.mark.parametrize("dtype", ["float64", "int32", "complex128", "uint8"])
def test_numpy_rawvec(echo, dtype):
    a = np.arange(12).astype(dtype)
    assert echo.send(a) is None
    b = echo.recv(timeout=5)
    assert isinstance(b, np.ndarray)
    assert b.dtype == np.dtype(dtype)
    assert np.array_equal(b, a)


def test_buffer_type_table_exhaustive():
    raw = pymizu._pymizu.MIZU_TYPE_RAW
    int32 = pymizu._pymizu.MIZU_TYPE_INT
    int64 = pymizu._pymizu.MIZU_TYPE_INT64
    real = pymizu._pymizu.MIZU_TYPE_REAL
    cplx = pymizu._pymizu.MIZU_TYPE_CPLX
    lgl = pymizu._pymizu.MIZU_TYPE_LGL
    rows = {
        "B": {1: (raw, 0, 1, 1)},
        "b": {1: (int32, 1, 1, 4)},
        "h": {2: (int32, 2, 2, 4)},
        "H": {2: (int32, 3, 2, 4)},
        "i": {4: (int32, 0, 4, 4)},
        "l": {4: (int32, 0, 4, 4), 8: (int64, 0, 8, 8)},
        "q": {8: (int64, 0, 8, 8)},
        "I": {4: (real, 4, 4, 8)},
        "L": {4: (real, 4, 4, 8), 8: (int64, 5, 8, 8)},
        "Q": {8: (int64, 5, 8, 8)},
        "e": {2: (real, 6, 2, 8)},
        "f": {4: (real, 7, 4, 8)},
        "d": {8: (real, 0, 8, 8)},
        "?": {1: (lgl, 8, 1, 4)},
        "Zf": {8: (cplx, 10, 8, 16)},
        "Zd": {16: (cplx, 0, 16, 16)},
    }
    for fmt in [chr(i) for i in range(1, 128)] + ["Zf", "Zd"]:
        for prefix in ("", "=", "<", ">", "!"):
            for width in range(18):
                row = rows.get(fmt, {}).get(width)
                expected = (0, 0, -1, 0, 0)
                if row is not None and prefix in ("", "=", "<"):
                    wire, cvt, w_in, w_out = row
                    expected = (
                        wire if cvt == 0 else 0,
                        wire,
                        cvt,
                        w_in,
                        w_out,
                    )
                assert (
                    pymizu._pymizu._buffer_type_probe(prefix + fmt, width)
                    == expected
                ), (prefix + fmt, width)
    assert pymizu._pymizu._buffer_type_probe(None, 1) == (raw, raw, 0, 1, 1)
    for fmt in (None, "", "=", "<", "dd", "Z", "ZZd", "é"):
        for width in range(18):
            expected = (
                (raw, raw, 0, 1, 1)
                if fmt is None and width == 1
                else (0, 0, -1, 0, 0)
            )
            assert pymizu._pymizu._buffer_type_probe(fmt, width) == expected


def test_numpy_scalar_and_0d_roundtrip(echo):
    # numpy scalars and 0-d arrays keep type and shape: the codec's
    # numpy row, not the raw tier's 1-D length-1 read
    cases = [
        np.float64(3.5),
        np.int32(-7),
        np.int64(1 << 40),
        np.uint8(9),
        np.complex128(1 + 2j),
        np.array(3.5),
        np.array(7, dtype=np.int32),
    ]
    for v in cases:
        assert echo.send(v) is None
        r = echo.recv(timeout=5)
        assert type(r) is type(v)
        assert getattr(r, "shape", None) == v.shape
        assert getattr(r, "dtype", None) == v.dtype
        assert bool(np.all(r == v))


def test_numpy_gate_fallbacks(echo):
    # 2-D, non-contiguous, and unmappable dtypes fall to pickle, which
    # preserves shape and dtype exactly. (Mappable-but-non-identity
    # dtypes — uint64, bool — convert instead: see test_arrow.py.)
    cases = [
        np.arange(12, dtype=np.float64).reshape(3, 4),
        np.arange(20, dtype=np.float64)[::2],
    ]
    for a in cases:
        assert echo.send(a) is None
        b = echo.recv(timeout=5)
        assert b.dtype == a.dtype and b.shape == a.shape
        assert np.array_equal(b, a)
    # a big-endian array is never misread as native: it falls to pickle,
    # and numpy's pickle normalizes the byte order (values stay correct)
    a = np.arange(5, dtype=np.int16).astype(">i2")
    assert echo.send(a) is None
    assert np.array_equal(echo.recv(timeout=5), a)


def test_ndarray_subclasses_keep_pickle(echo):
    # a strict ndarray subclass leaves the buffer branch for pickle: the
    # raw tier would carry the base buffer only — a MaskedArray would lose
    # its mask, a units-carrying subclass its attribute
    m = np.ma.MaskedArray([1.0, 2.0, 3.0], mask=[True, False, False])
    assert echo.send(m) is None
    r = echo.recv(timeout=5)
    assert isinstance(r, np.ma.MaskedArray)
    assert list(r.mask) == [True, False, False]
    assert list(r.data) == [1.0, 2.0, 3.0]

    c = CarryArray([1.0, 2.0], tag="kept")
    assert echo.send(c) is None
    r = echo.recv(timeout=5)
    assert type(r) is CarryArray
    assert r.tag == "kept"
    assert list(r) == [1.0, 2.0]


def test_bytes_and_array_subclasses_keep_pickle(echo):
    # bytes / array.array subclasses leave the buffer branch for pickle:
    # the raw tier is exact-type only, same as the ndarray subclasses
    for x in (BytesSubclass(b"abc"), ArraySubclass("i", [1, 2, 3])):
        assert echo.send(x) is None
        r = echo.recv(timeout=5)
        assert type(r) is type(x)
        assert r == x


def test_memmap_roundtrips_as_memmap(echo, tmp_path):
    # its pickle yields a memmap (numpy embeds the data), so the subclass
    # rejection costs it nothing against raw staging
    a = np.memmap(tmp_path / "m.dat", dtype=np.float64, mode="w+", shape=4)
    a[:] = [1.5, 2.5, 3.5, 4.5]
    a.flush()
    assert echo.send(a) is None
    r = echo.recv(timeout=5)
    assert isinstance(r, np.memmap)
    assert list(r) == [1.5, 2.5, 3.5, 4.5]


# -- zero-copy views (SHM_VEC) ----------------------------------------------


def _exporter(arr):
    base = getattr(arr, "base", None)
    while base is not None and not hasattr(base, "refcount"):
        base = getattr(base, "base", None)
    return base


def test_shm_vec_roundtrip(echo):
    # past MIZU_ZC_FLOOR_RAW the copy tiers give way to a zero-copy view —
    # the gate rejects subclasses only, so an exact ndarray arrives as a
    # view over the shared pages
    itemsize = np.dtype(np.float64).itemsize
    floor = max(
        pymizu._pymizu.MIZU_ZC_FLOOR,
        pymizu._pymizu.MIZU_ZC_FLOOR_RAW,
    )
    n = floor // itemsize + 1
    a = np.arange(n, dtype=np.float64)
    assert echo.send(a) is None
    b = echo.recv(timeout=5)
    assert type(b) is np.ndarray
    assert b.dtype == np.float64
    assert np.array_equal(b, a)
    assert not b.flags.writeable
    assert pymizu._pymizu._view_check(b)
    assert _exporter(b) is not None  # a view over the shared pages, not a copy


def test_shm_vec_bytes(echo):
    a = bytes(range(256)) * (pymizu._pymizu.MIZU_ZC_FLOOR_RAW // 256 + 1)
    assert echo.send(a) is None
    b = echo.recv(timeout=5)
    assert bytes(b) == a
    assert _exporter(b) is not None


def test_shm_vec_recycles_region_with_garbage_header():
    h, p = chan_pair()
    garbage = {"x" * 400000}
    try:
        assert h.send(garbage) is None
        assert p.recv(timeout=5) == garbage
        a = np.arange(40000, dtype=np.float64)
        assert h.send(a) is None
        b = p.recv(timeout=5)
        assert _exporter(b).flags == 0
        assert np.array_equal(b, a)
    finally:
        p.destroy()
        h.destroy()


def test_shm_vec_refcount(echo):
    a = np.arange(100000, dtype=np.float64)
    assert echo.send(a) is None
    b = echo.recv(timeout=5)
    exp = _exporter(b)
    # our view's loan; the producer's drops at its next reap point
    assert exp.refcount >= 1
    del b, exp
    gc.collect()
    assert echo.send(a) is None  # the region recycles; the peer lives on
    assert np.array_equal(echo.recv(timeout=5), a)


def test_shm_vec_small_stays_copy(echo):
    itemsize = np.dtype(np.float64).itemsize
    n = pymizu._pymizu.MIZU_ZC_FLOOR // itemsize - 1
    a = np.arange(n, dtype=np.float64)
    assert echo.send(a) is None
    b = echo.recv(timeout=5)
    assert np.array_equal(b, a)
    assert not pymizu._pymizu._view_check(b)
    assert _exporter(b) is None


REF_VARIANTS_PEER = """
import numpy as np
import pymizu
while True:
    x = ch.recv()
    if x is pymizu.CLOSED or x is pymizu.PEER_GONE:
        break
    ch.send(x[1:])  # a slice: by value
    ch.send(x.view(np.int32))  # a dtype view: by value
    ch.send(x.base)  # the _ShmView itself: REF
"""


def test_view_echo_crosses_by_reference(echo):
    # a received view sent on whole is a REF — the region's name, no
    # payload bytes — and the peer marks the region REFHELD first
    a = np.arange(100000, dtype=np.float64)
    assert echo.send(a) is None
    b = echo.recv(timeout=5)
    exp = _exporter(b)
    assert exp is not None
    assert exp.flags & pymizu._pymizu.MIZU_ZC_FLAG_REFHELD
    assert np.array_equal(b, a)


def test_view_slice_and_dtype_view_go_by_value():
    ch = pymizu.Channel.create(REF_VARIANTS_PEER)
    try:
        a = np.arange(100000, dtype=np.float64)
        assert ch.send(a) is None
        sl = ch.recv(timeout=5)
        dv = ch.recv(timeout=5)
        whole = ch.recv(timeout=5)
        assert np.array_equal(sl, a[1:])
        assert np.array_equal(dv, a.view(np.int32))
        assert np.array_equal(whole, a)
        # the copies land in fresh regions of the peer's own; only the
        # whole re-send names the sent region, now REFHELD
        assert not (_exporter(sl).flags & pymizu._pymizu.MIZU_ZC_FLAG_REFHELD)
        assert not (_exporter(dv).flags & pymizu._pymizu.MIZU_ZC_FLAG_REFHELD)
        assert _exporter(whole).flags & pymizu._pymizu.MIZU_ZC_FLAG_REFHELD
    finally:
        ch.close()


# -- the consumer-side view cache -------------------------------------------


def test_view_cache_recycled_name(echo):
    # a released region rejoins the producer's free list and reuses its
    # name: repeat reads hit the cached mapping and must see new content
    for i in range(10):
        a = np.full(100000, i, dtype=np.float64)
        assert echo.send(a) is None
        b = echo.recv(timeout=5)
        assert _exporter(b) is not None
        assert np.array_equal(b, a)
        del b
        gc.collect()


def test_view_cache_eviction_with_live_views(echo):
    # more distinct live regions than MIZU_OPEN_CACHE_MAX: evicted owners
    # keep their mappings until the last view is gone
    xs = [
        np.full(100000, i, dtype=np.float64)
        for i in range(pymizu._pymizu.MIZU_OPEN_CACHE_MAX + 4)
    ]
    views = []
    for a in xs:
        assert echo.send(a) is None
        views.append(echo.recv(timeout=5))
    for a, b in zip(xs, views, strict=True):
        assert np.array_equal(b, a)
        if not CHURN_FALLBACK:
            assert _exporter(b) is not None
    # Linux: holding this many live views trips the producer's churn flag
    # (a free-list miss with an unreclaimable lent ledger), and staging
    # falls back to the copy tiers by design — the view assertion above
    # would fail on the copies, so it is macOS/Windows-only


def test_view_survives_channel_destroy(echo):
    a = np.arange(100000, dtype=np.float64)
    assert echo.send(a) is None
    b = echo.recv(timeout=5)
    assert _exporter(b) is not None
    echo.destroy()
    assert np.array_equal(b, a)  # the live view pins the mapping


@pytest.mark.parametrize("stream", [b"R", b"B", b"X", b"A"])
def test_r_private_stream_dispatch(stream):
    # literal first bytes pin the R compact codec and native serializations:
    # each declines with the classed foreign-payload error, not "unrecognized"
    with pytest.raises(pymizu.ForeignPayloadError, match="R payload"):
        pymizu._pymizu._read_stream(stream)


def test_unrecognized_stream_is_a_foreign_payload():
    # any unrecognized first byte is the same recoverable class (the
    # default arm — future-proof against a third binding's codec)
    with pytest.raises(
        pymizu.ForeignPayloadError, match="unrecognized payload"
    ):
        pymizu._pymizu._read_stream(b"\x01")


def test_codec_nested_stream_dispatch():
    stream = (
        b"P"
        + b"l"
        + (2).to_bytes(4, "little")
        + b"i"
        + (1).to_bytes(8, "little")
        + b"l"
        + (1).to_bytes(4, "little")
        + b"i"
        + (2).to_bytes(8, "little")
    )
    assert pymizu._pymizu._read_stream(stream) == [1, [2]]


def test_codec_deep_stream_is_corrupt():
    # nesting past PYMIZU_CODEC_MAXDEPTH fails the depth bound: the
    # corrupt-slot error, which is also an old build's answer to a nested
    # stream
    stream = (
        b"P"
        + (b"l" + (1).to_bytes(4, "little"))
        * (pymizu._pymizu.PYMIZU_CODEC_MAXDEPTH + 1)
        + b"l"
        + (0).to_bytes(4, "little")
    )
    with pytest.raises(pymizu.MizuError, match="corrupt payload slot"):
        pymizu._pymizu._read_stream(stream)


def test_recv_batch_stops_before_a_foreign_payload():
    # [ok, declined, ok]: the batch returns the prefix, the decline
    # surfaces (consumed) on the next receive, and the ring keeps flowing
    host, peer = chan_pair()
    try:
        peer.send("a")
        pymizu._pymizu._channel_send_raw(peer._h, b"R")
        peer.send("c")
        assert host.recv_batch(3, timeout=1) == ["a"]
        with pytest.raises(pymizu.ForeignPayloadError, match="R payload"):
            host.recv(timeout=1)
        assert host.recv(timeout=1) == "c"
    finally:
        host.destroy()
        peer.destroy()


@pytest.mark.parametrize("burst", [False, True], ids=["batch", "burst"])
def test_nonblocking_recv_preserves_decline_prefix(burst):
    host, peer = chan_pair()

    def receive(n):
        if burst:
            return host._h._recv_burst(n)
        return host.recv_batch(n, timeout=0)

    try:
        peer.send("a")
        pymizu._pymizu._channel_send_raw(peer._h, b"R")
        peer.send("c")
        assert receive(3) == ["a"]
        with pytest.raises(pymizu.ForeignPayloadError, match="R payload"):
            receive(3)
        assert receive(3) == ["c"]
    finally:
        host.destroy()
        peer.destroy()


def test_unpickle_failure_is_consumed():
    # unpickling raises a plain Exception on the host — a content failure:
    # the read consumes the slot, so the next message arrives instead of
    # the ring wedging behind the decline
    ch = pymizu.Channel.create(
        "from tests.helpers import FailOnUnpickle\n"
        "ch.send('a')\n"
        "ch.send(FailOnUnpickle())\n"
        "ch.send('c')\n"
    )
    try:
        assert ch.recv(timeout=10) == "a"
        with pytest.raises(ValueError, match="unpickle failure"):
            ch.recv(timeout=10)
        assert ch.recv(timeout=10) == "c"
    finally:
        ch.close()


def test_control_flow_raise_keeps_the_slot():
    # unpickling raises SystemExit (the BaseException control-flow tier,
    # which describes the process, never the message bytes): never
    # consumed — the same failure reproduces on the next receive
    ch = pymizu.Channel.create(
        "from tests.helpers import ExitOnUnpickle\n"
        "ch.send('a')\n"
        "ch.send(ExitOnUnpickle())\n"
        "ch.send('c')\n"
    )
    try:
        assert ch.recv(timeout=10) == "a"
        with pytest.raises(SystemExit):
            ch.recv(timeout=10)
        with pytest.raises(SystemExit):
            ch.recv(timeout=10)
    finally:
        # no orderly close: a control-flow raise from payload code is a
        # sender bug; the exclusion serves the transient case (a real
        # Ctrl-C whose retry succeeds)
        ch.destroy()


def test_recv_batch_keeps_prefix():
    # a read failure past the batch's first message ends it with the
    # consumed prefix; the next receive reproduces the failure and
    # consumes, and the one after reads on. send_batch's single tail store
    # publishes both messages atomically, so the batch provably reaches
    # the failing read.
    ch = pymizu.Channel.create(
        "from tests.helpers import FailOnUnpickle\n"
        "ch.send_batch(['a', FailOnUnpickle()])\n"
        "ch.send('c')\n"
    )
    try:
        assert ch.recv_batch(4, timeout=10) == ["a"]
        with pytest.raises(ValueError, match="unpickle failure"):
            ch.recv(timeout=10)
        assert ch.recv(timeout=10) == "c"
    finally:
        ch.close()


def test_recv_batch_interrupt_propagates():
    # a BaseException-only raise out of the unpickle is not cleared with
    # the prefix: the batch propagates it (the prefix is lost), and the
    # unconsumed slot reproduces it on the next receive
    ch = pymizu.Channel.create(
        "from tests.helpers import ExitOnUnpickle\n"
        "ch.send_batch(['a', ExitOnUnpickle()])\n"
        "ch.send('c')\n"
    )
    try:
        with pytest.raises(SystemExit):
            ch.recv_batch(4, timeout=10)
        with pytest.raises(SystemExit):
            ch.recv(timeout=10)
    finally:
        ch.destroy()


# -- R interop (the view tier against an mizu peer) --------------------------

_RSCRIPT = shutil.which("Rscript")


def _r_available():
    if _RSCRIPT is None:
        return False
    return (
        subprocess.run(
            [_RSCRIPT, "-e", "library(mizu)"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


r_only = pytest.mark.skipif(
    not _r_available(), reason="R with mizu not installed"
)

_R_ECHO = """
repeat {
  x <- mizu_recv(ch, timeout = 30)
  if (inherits(x, "mizu_sentinel")) break
  mizu_send(ch, x)
}
"""


def _r_channel(expr_src):
    # the drop is the peer's bootstrap expression as an MIZU_DROP_R-tagged
    # serialize stream; the launcher runs the R-side peer entry
    import tempfile

    with tempfile.NamedTemporaryFile(
        suffix=".rds", delete_on_close=False
    ) as f:
        path = f.name
        f.close()
        subprocess.run(
            [
                _RSCRIPT,
                "-e",
                f'con <- file("{path}", "wb");'
                f" serialize(quote({expr_src}), con, xdr = FALSE); close(con)",
            ],
            capture_output=True,
            check=True,
        )
        with open(path, "rb") as f:
            drop = f.read()
    h = pymizu._pymizu._channel_new(
        16384, 256, 4 * 1024 * 1024, False, b"R" + drop
    )
    proc = subprocess.Popen([_RSCRIPT, "-e", f'mizu:::peer_main("{h.token}")'])
    if not h.ready_wait(30):
        h.destroy()
        proc.kill()
        raise pymizu.StartupError("pymizu: R peer failed to attach")
    ch = pymizu.Channel._wrap(h)
    ch._proc = proc
    return ch


@r_only
def test_r_interop_shm_vec_echo():
    # Python produces SHM_VEC; R receives a view and re-sends it, which
    # crosses back as REF — resolved to a view over the same region
    ch = _r_channel(_R_ECHO)
    try:
        a = np.arange(1000000, dtype=np.float64)  # 8 MB
        assert ch.send(a) is None
        b = ch.recv(timeout=10)
        assert isinstance(b, np.ndarray)
        assert np.array_equal(b, a)
        assert _exporter(b) is not None
    finally:
        ch.close()


@r_only
def test_r_interop_view_cache_sharing():
    # R re-sends its view twice: both cross as REF naming the same region,
    # so the second read hits the view cache — one mapping, one address
    ch = _r_channel(
        "{ x <- mizu_recv(ch, timeout = 30)\n"
        "  mizu_send(ch, x)\n"
        "  mizu_send(ch, x)\n" + _R_ECHO + " }"
    )
    try:
        a = np.arange(1000000, dtype=np.float64)
        assert ch.send(a) is None
        b1 = ch.recv(timeout=10)
        b2 = ch.recv(timeout=10)
        assert _exporter(b1) is not None and _exporter(b2) is not None
        assert np.array_equal(b1, a) and np.array_equal(b2, a)
        assert b1.ctypes.data == b2.ctypes.data
    finally:
        ch.close()


@r_only
def test_r_interop_r_produces():
    # R produces SHM_VEC (a plain vector stages as a layout region)
    ch = _r_channel(
        "{ mizu_send(ch, cumsum(rep(1.0, 1000000)))\n" + _R_ECHO + " }"
    )
    try:
        b = ch.recv(timeout=10)
        assert isinstance(b, np.ndarray)
        assert b.dtype == np.float64
        assert np.array_equal(b, np.arange(1, 1000001, dtype=np.float64))
        assert _exporter(b) is not None
    finally:
        ch.close()


@r_only
def test_r_interop_named_vector_crosses():
    # a named atomic vector crosses with its names (MIZU_CAP_LABELED):
    # the layout write + {names} blob homes a DimArray carrying them
    np = pytest.importorskip("numpy")
    src = (
        "{ y <- cumsum(rep(1.0, 1000000));"
        " names(y) <- paste0('n', seq_along(y));"
        " mizu_send(ch, y)\n" + _R_ECHO + " }"
    )
    ch = _r_channel(src)
    try:
        got = ch.recv(timeout=10)
        assert isinstance(got, pymizu.DimArray)
        assert got.dtype == np.dtype("f8")
        assert got[0] == 1.0 and got[-1] == 1000000.0
        assert got.names is not None
        assert got.names[0] == "n1" and got.names[-1] == "n1000000"
    finally:
        ch.close()


@r_only
def test_r_interop_list_crosses():
    # an R list is the interchange stream ('I' magic): it crosses to a
    # Python list
    ch = _r_channel("{ mizu_send(ch, list(1L, 2.5, 'x'))\n" + _R_ECHO + " }")
    try:
        assert ch.recv(timeout=10) == [1, 2.5, "x"]
    finally:
        ch.close()


@r_only
def test_r_interop_string_vector_crosses():
    # a character vector past the zero-copy floor: pymizu declares
    # MIZU_CAP_MIZS, so R stages MIZS — a region-backed string view whose
    # to_list() is the explicit copy (below the floor, the strv copy)
    ch = _r_channel("{ mizu_send(ch, rep('x', 100000))\n" + _R_ECHO + " }")
    try:
        v = ch.recv(timeout=10)
        assert type(v).__name__ == "_ShmStrView"
        assert v.to_list() == ["x"] * 100000
    finally:
        ch.close()


def test_peer_error_sends_an_err_stream_before_exit():
    ch = pymizu.Channel.create("ch.send(1.5)\nraise ValueError('boom')\n")
    try:
        assert ch.recv(timeout=10) == 1.5
        v = ch.recv(timeout=10)
        assert pymizu.is_remote_error(v)
        assert v.remote_type == "ValueError"
        assert str(v) == "ValueError: boom"
        # the traceback truncates to its share of the inline budget
        assert v.detail.startswith("Traceback (most recent call last):")
        detail_budget = err_detail_budget(
            ch.info()["inline_max"], v.remote_type, "boom"
        )
        assert len(v.detail.encode()) <= detail_budget
        assert ch.recv(timeout=10) is pymizu.CLOSED
    finally:
        ch.close()


def test_peer_system_exit_sends_no_error_value():
    ch = pymizu.Channel.create("import sys\nch.send(1.5)\nsys.exit(3)\n")
    try:
        assert ch.recv(timeout=10) == 1.5
        assert ch.recv(timeout=10) is pymizu.CLOSED
    finally:
        ch.close()
    # an orderly exit: no traceback, no err stream, exit status 0
    assert ch._proc.wait() == 0


def test_peer_keyboard_interrupt():
    # a KeyboardInterrupt out of the peer source: the interrupt exit
    # status, no err stream
    ch = pymizu.Channel.create("raise KeyboardInterrupt")
    try:
        assert ch.recv(timeout=10) is pymizu.CLOSED
    finally:
        ch.close()
    assert ch._proc.wait() == 2


@r_only
def test_r_interop_string_view_maps_by_ref():
    # a received MIZS view as map x on a spec map crosses as one ref leaf:
    # the workers resolve it and read elements off the shared pages (the
    # string view's one copy is its to_list())
    ch = _r_channel("{ mizu_send(ch, rep('x', 100000))\n" + _R_ECHO + " }")
    try:
        v = ch.recv(timeout=10)
        assert type(v).__name__ == "_ShmStrView"
        p = pymizu.Pool.create(2)
        try:
            out = p.map(pymizu.call("builtins.len"), v).collect(timeout=30)
        finally:
            p.stop()
        assert out == [1] * 100000
    finally:
        ch.close()
