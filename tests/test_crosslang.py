"""Cross-language round-trips: real R and Python peer processes in both
directions, with real user programs crossing as MIZU_DROP_SOURCE drops.
Skipped unless Rscript and the installed mizu package (with the source-drop
path) are present — the skip_if_no_child_mizu() mirror."""

import gc
import os
import pathlib
import pickle
import shutil
import subprocess
import sys
import time
import warnings

import pytest
from tests.helpers import (
    _exporter,
    export_then_ack,
    foreign_pair,
    frames_report,
    kill_and_reap,
)

import pymizu
import pymizu._r
from pymizu import _pymizu

RSCRIPT = shutil.which("Rscript")
REPO_PY = str(pathlib.Path(pymizu.__file__).resolve().parent.parent)

R_ECHO = """
repeat {
  x <- mizu::mizu_recv(ch, timeout = 30)
  if (inherits(x, "mizu_sentinel")) break
  mizu::mizu_send(ch, x)
}
"""


@pytest.fixture(scope="module")
def r_arrow(r_mizu):
    """The R peer's arrow + nanoarrow packages (the uint64 frame exchange
    constructs through arrow and exports through nanoarrow)."""
    import subprocess

    probe = subprocess.run(
        [
            "Rscript",
            "-e",
            "if (!all(vapply(c('arrow', 'nanoarrow'), requireNamespace, "
            "TRUE, quietly = TRUE))) quit('no', 1)",
        ],
        capture_output=True,
    )
    if probe.returncode != 0:
        pytest.skip("R arrow/nanoarrow packages not available")
    return r_mizu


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


def test_r_launcher_missing_rscript():
    with pytest.raises(pymizu.MizuError, match="Rscript interpreter"):
        pymizu.r_launcher(rscript="/nonexistent/Rscript")


def test_r_launcher_rscript_not_on_path(monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(pymizu.MizuError, match="Rscript"):
        pymizu.r_launcher()


def test_r_launcher_probe_fails():
    # a real executable that cannot answer the probe (nonzero exit)
    with pytest.raises(pymizu.MizuError, match="mizu"):
        pymizu.r_launcher(rscript=sys.executable)


@pytest.mark.skipif(os.name == "nt", reason="the fake is a shell script")
def test_r_launcher_probe_malformed_output(tmp_path):
    # the probe exits 0 without the (script, libpaths) line pair
    fake = tmp_path / "Rscript"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    with pytest.raises(pymizu.MizuError, match="mizu"):
        pymizu.r_launcher(rscript=str(fake))


@pytest.mark.skipif(os.name == "nt", reason="the fake is a shell script")
def test_r_launcher_probe_failure_detail(tmp_path):
    # the probe's exit status and stderr tail ride the error: the probe
    # runs in this process's environment, which a shell cannot reproduce
    fake = tmp_path / "Rscript"
    fake.write_text('#!/bin/sh\necho "no package mizu in: /lib" >&2\nexit 1\n')
    fake.chmod(0o755)
    with pytest.raises(pymizu.MizuError) as info:
        pymizu.r_launcher(rscript=str(fake))
    msg = str(info.value)
    assert "needs the R package 'mizu'" in msg
    assert "exit status 1" in msg
    assert "no package mizu in: /lib" in msg


def test_r_launcher_probe_cache_hit(tmp_path, monkeypatch):
    # a live cache entry is served without running the probe: a real
    # interpreter that cannot answer it, so a returned launcher proves
    # the hit
    script = tmp_path / "mizu-child.R"
    script.write_text("")
    monkeypatch.setitem(
        pymizu._r._cache, sys.executable, (str(script), ("/lib",))
    )
    launcher = pymizu.r_launcher(rscript=sys.executable)
    assert callable(launcher)


def test_r_launcher_stale_probe_cache(tmp_path, monkeypatch):
    # a cache entry whose child script has vanished re-probes and fails
    # fast, rather than returning a launcher that dies at spawn
    monkeypatch.setitem(
        pymizu._r._cache,
        sys.executable,
        (str(tmp_path / "gone.R"), ("/lib",)),
    )
    with pytest.raises(pymizu.MizuError, match="mizu"):
        pymizu.r_launcher(rscript=sys.executable)


@pytest.mark.skipif(os.name == "nt", reason="the fake is a shell script")
def test_r_launcher_stale_cache_reprobes(tmp_path, monkeypatch):
    script = tmp_path / "mizu-child.R"
    script.write_text("")
    fake = tmp_path / "Rscript"
    fake.write_text(f'#!/bin/sh\nprintf "%s\\n%s\\n" "{script}" "/lib"\n')
    fake.chmod(0o755)
    monkeypatch.setitem(
        pymizu._r._cache, str(fake), (str(tmp_path / "gone.R"), ("/old",))
    )
    launcher = pymizu.r_launcher(rscript=str(fake))
    assert callable(launcher)
    assert pymizu._r._cache[str(fake)] == (str(script), ("/lib",))


def test_r_spawn_libpaths_each_own_argv_entry(tmp_path, monkeypatch):
    # each library path crosses as its own hex argv entry: a joined
    # path.sep blob would break an element containing the separator
    script = tmp_path / "mizu-child.R"
    script.write_text("")
    monkeypatch.setitem(
        pymizu._r._cache,
        sys.executable,
        (str(script), ("/a:b", "/c")),
    )
    seen = {}

    class _Popen:
        def __init__(self, argv, stdout=None, stderr=None):
            seen["argv"] = argv

    monkeypatch.setattr(pymizu._r._subprocess, "Popen", _Popen)
    launcher = pymizu.r_launcher(rscript=sys.executable)
    launcher("1a2b_3c4d")
    assert seen["argv"][3:] == [b"/a:b".hex(), b"/c".hex()]


def test_live_r_policy_and_morsel_geometry_parity(r_mizu):
    from pymizu import _aio, _map

    code = """
p <- mizu::mizu_pool(4L)
st <- mizu:::map_stage(
  p, integer(4L * mizu:::map_morsels_per_runner * 100L), identity, list(),
  template = integer(1L)
)
mizu::mizu_pool_stop(p)
cat(c(
  mizu:::notify_quantum_n, mizu:::map_morsel_cap,
  mizu:::map_morsels_per_runner, st[["R"]], st[["ms"]], st[["nm"]]
))
"""
    result = subprocess.run(
        [RSCRIPT, "-e", code], check=True, capture_output=True, text=True
    )
    values = tuple(int(value) for value in result.stdout.split())
    assert values[:3] == (
        _aio._QUANTUM_N,
        _map._MORSEL_CAP,
        _map._MORSELS_PER_RUNNER,
    )
    assert values[3:] == _map._morsel_geometry(
        4 * _map._MORSELS_PER_RUNNER * 100, None, 4, 4, 4
    )


def _settled_refcount(view, timeout=20.0, target=1):
    """The region's refcount with R's producer loan waited out.

    R's loan drops at its first parked-recv reap past the consumer's
    head publish (one interrupt-bound park cycle, <= 2 s), so an exact
    refcount read taken at a fixed point races that cadence. Waits for
    `target` (by default the floor of one, the consumer's wrap); a
    deadline expiry fails loudly rather than asserting a stale read.
    """
    deadline = time.monotonic() + timeout
    rc = view.refcount
    while rc != target and time.monotonic() < deadline:
        time.sleep(0.05)
        rc = view.refcount
    if rc != target:
        raise TimeoutError(f"refcount {rc} never settled to {target}")
    return rc


R_REF_RELAY = """
x <- runif(2e5)
mizu::mizu_send(ch, x)
y <- mizu::mizu_recv(ch, timeout = 30)
flags <- .Call(mizu:::mizu_zc_refcount, y)[[2L]]
mizu::mizu_send(ch, c(
  .Call(mizu:::mizu_zc_view_check, y),
  flags %% 2L == 1L,
  identical(y, x)
))
"""


def test_r_peer_view_relayed_by_reference(r_mizu):
    # R -> Python -> R: the return hop is a REF naming R's own region, so
    # R gets a view of it (REFHELD) that is identical() to what it sent
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_REF_RELAY, launcher=r_mizu)
    try:
        v = ch.recv(30)
        assert ch.send(v) is None
        assert np.asarray(ch.recv(30)).tolist() == [1, 1, 1]
    finally:
        ch.close()


R_NESTED_FRAME = """
df1 <- data.frame(i = seq_len(50000L), x = runif(50000))
df2 <- data.frame(i = rev(seq_len(50000L)), x = runif(50000))
mizu::mizu_send(ch, list(a = df1, b = df2))
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, df1))
mizu::mizu_send(ch, df2)
z <- mizu::mizu_recv(ch, timeout = 30)
is_view <- .Call(mizu:::mizu_zc_view_check, z$x)
mizu::mizu_send(ch, c(identical(z, df2), is_view))
"""


def test_r_peer_nested_frame_resent_alone(r_mizu):
    # a data frame received inside a list shares the list's region: sent
    # on by itself it crosses by value as that one frame, never as the
    # region's name (the whole list). A frame that is its region's root
    # still relays by reference
    pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_NESTED_FRAME, launcher=r_mizu)
    try:
        got = ch.recv(30)
        assert sorted(got) == ["a", "b"]
        ch.send(got["a"])
        assert ch.recv(30) is True
        ch.send(ch.recv(30))
        assert list(ch.recv(30)) == [True, True]
    finally:
        ch.close()


R_STR_VIEW = """
x <- rep(c("hello", NA_character_, "", "héllo ✓", strrep("long ", 2000)),
         length.out = 20000)
mizu::mizu_send(ch, x)
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_r_peer_string_vector_view(r_mizu):
    ch = pymizu.Channel.create(R_STR_VIEW, launcher=r_mizu)
    try:
        v = ch.recv(30)
        assert type(v).__name__ == "_ShmStrView"
        want = ["hello", None, "", "héllo ✓", "long " * 2000]
        got = v.to_list()
        assert len(got) == 20000
        assert got[:5] == want and got[5:10] == want
    finally:
        ch.close()


def test_r_peer_string_view_arrow(r_mizu):
    # the string block is Arrow large_utf8-shaped: the export hands the
    # three buffers (validity bitmap, i64 offsets, packed bytes) in place —
    # the export's counted loan returns the refcount to baseline when the
    # consumer releases
    pa = pytest.importorskip("pyarrow")
    ch = pymizu.Channel.create(R_STR_VIEW, launcher=r_mizu)
    try:
        v = ch.recv(30)
        rc0 = _settled_refcount(v)
        arr = pa.array(v)
        assert v.refcount == rc0 + 1
        assert arr.type == pa.large_string()
        assert arr.null_count == 4000
        want = ["hello", None, "", "héllo ✓", "long " * 2000]
        assert arr.slice(0, 10).to_pylist() == want + want
        del arr
        gc.collect()
        assert v.refcount == rc0
    finally:
        ch.close()


def test_r_peer_string_view_polars(r_mizu):
    pl = pytest.importorskip("polars")
    ch = pymizu.Channel.create(R_STR_VIEW, launcher=r_mizu)
    try:
        s = pl.Series(ch.recv(30))
        assert s.dtype == pl.String and len(s) == 20000
        assert s.null_count() == 4000
        assert s.head(6).to_list() == [
            "hello",
            None,
            "",
            "héllo ✓",
            "long " * 2000,
            "hello",
        ]
    finally:
        ch.close()


R_STR_RELAY = """
x <- rep(c("alpha", NA_character_, "beta", strrep("s", 5000)),
         length.out = 3000)
mizu::mizu_send(ch, x)
y <- mizu::mizu_recv(ch, timeout = 30)
flags <- .Call(mizu:::mizu_zc_refcount, y)[[2L]]
mizu::mizu_send(ch, c(
  .Call(mizu:::mizu_zc_view_check, y),
  flags %% 2L == 1L,
  identical(y, x)
))
"""


def test_r_peer_string_view_relayed_by_reference(r_mizu):
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_STR_RELAY, launcher=r_mizu)
    try:
        v = ch.recv(30)
        assert type(v).__name__ == "_ShmStrView"
        assert ch.send(v) is None
        assert np.asarray(ch.recv(30)).tolist() == [1, 1, 1]
    finally:
        ch.close()


PY_ECHO = """
while True:
    x = ch.recv(30)
    if pymizu.is_sentinel(x):
        break
    ch.send(x)
"""


def test_py_peer_string_view_echo(r_mizu):
    # Python -> Python: a received string view re-sent crosses as REF; the
    # echo peer's read resolves it to the same region's string view
    r_ch = pymizu.Channel.create(R_STR_VIEW, launcher=r_mizu)
    py_ch = pymizu.Channel.create(
        "import pymizu\n" + PY_ECHO,
    )
    try:
        v = r_ch.recv(30)
        assert type(v).__name__ == "_ShmStrView"
        assert py_ch.send(v) is None
        back = py_ch.recv(30)
        assert type(back).__name__ == "_ShmStrView"
        assert back.to_list()[:5] == [
            "hello",
            None,
            "",
            "héllo ✓",
            "long " * 2000,
        ]
    finally:
        py_ch.close()
        r_ch.close()


R_MIZS_ECHO = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, .Call(mizu:::mizu_zc_view_check, x))
mizu::mizu_send(ch, x)
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_py_peer_str_list_zero_copy(r_mizu):
    # a list[str] past the floor crosses as one MIZS layout write: R wraps
    # a character-vector view of the region (no copy), and the echo hops
    # back by reference (REF) to a second _ShmStrView
    ch = pymizu.Channel.create(R_MIZS_ECHO, launcher=r_mizu)
    try:
        n = 200_000
        xs = [f"héllo ✓ {i}" if i % 3 else "" for i in range(n)]
        assert ch.send(xs) is None
        assert ch.recv(60)  # R's read was a MIZS view
        back = ch.recv(60)
        assert type(back).__name__ == "_ShmStrView"
        assert back.to_list() == xs
    finally:
        ch.close()


R_MIZS_NA = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, is.na(x))
mizu::mizu_send(ch, x)
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_py_peer_str_list_na_mapping(r_mizu):
    # None maps to NA_character_ (a cleared validity bit); "" is a
    # zero-length span with the bit set — is.na proves the distinction,
    # and the echo restores None exactly
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZS_NA, launcher=r_mizu)
    try:
        n = 50_000
        xs = [
            None if i % 7 == 0 else "" if i % 5 == 0 else f"s{i}"
            for i in range(n)
        ]
        assert ch.send(xs) is None
        na = np.asarray(ch.recv(60))
        assert na.tolist() == [x is None for x in xs]
        back = ch.recv(60)
        assert type(back).__name__ == "_ShmStrView"
        assert back.to_list() == xs
    finally:
        ch.close()


R_MIZS_COPY = r"""
x <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, c(!.Call(mizu:::mizu_zc_view_check, x),
                      identical(x, c("a", "b", NA_character_, ""))))
"""


def test_py_peer_str_list_below_floor_copies(r_mizu):
    # below the zc floor the 0x0b value copy serves: R receives a plain
    # character vector (no view, None as NA_character_), values intact —
    # the same home the MIZS tier picks past the floor
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZS_COPY, launcher=r_mizu)
    try:
        assert ch.send(["a", "b", None, ""]) is None
        assert np.asarray(ch.recv(30)).tolist() == [1, 1]
    finally:
        ch.close()


def _assert_labeled_string(got, want):
    if type(want).__name__ == "_ShmStrView":
        want = want.to_list()
    assert type(got) is pymizu.StringVector
    assert got == list(want)
    assert got.names == want.names
    assert got.dim == want.dim
    assert got.dimnames == want.dimnames
    assert got.axis_names == want.axis_names


def test_r_labeled_string_echo_below_and_past_floor(r_mizu):
    small = pymizu.StringVector(["a", None, "c"])
    small.names = ("first", None, "third")
    large = pymizu.StringVector(f"s{i}" for i in range(12000))
    large.dim = (2, 6000)
    large.dimnames = (("r1", None), tuple(f"c{i}" for i in range(6000)))
    large.axis_names = ("row", "column")
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        for value in (small, large):
            assert ch.send(value) is None
            back = ch.recv(30)
            if type(back).__name__ == "_ShmStrView":
                back = back.to_list()
            _assert_labeled_string(back, value)
    finally:
        ch.close()


def test_r_labeled_string_nested_leaf_and_ref(r_mizu):
    value = pymizu.StringVector(f"s{i}" for i in range(12000))
    value.names = tuple(f"n{i}" for i in range(12000))
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        nested = {"payload": [1, value], "pad": list(range(20000))}
        assert ch.send(nested) is None
        back = ch.recv(30)["payload"][1]
        assert type(back).__name__ == "_ShmStrView"
        assert back.names == value.names
        assert ch.send(back) is None
        back = ch.recv(30)
        assert type(back).__name__ == "_ShmStrView"
        assert back.names == value.names
        assert back.to_list() == list(value)
    finally:
        ch.close()


R_NAMED_STR_IDENTICAL = r"""
x <- setNames(c("a", NA_character_, "c"), c("first", NA_character_, "third"))
mizu::mizu_send(ch, x)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, x))
"""


def test_r_origin_named_string_identical_echo(r_mizu):
    ch = pymizu.Channel.create(R_NAMED_STR_IDENTICAL, launcher=r_mizu)
    try:
        got = ch.recv(30)
        assert got.names == ("first", None, "third")
        assert got == ["a", None, "c"]
        assert ch.send(got) is None
        assert ch.recv(30) is True
    finally:
        ch.close()


R_STR_MATRIX_IDENTICAL = r"""
x <- matrix(paste0("s", seq_len(12000L) - 1L), nrow = 2L)
dimnames(x) <- list(c("r1", NA_character_), paste0("c", seq_len(6000L)))
names(dimnames(x)) <- c("row", "column")
mizu::mizu_send(ch, x)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, x))
"""


def test_r_origin_string_matrix_identical_ref_echo(r_mizu):
    ch = pymizu.Channel.create(R_STR_MATRIX_IDENTICAL, launcher=r_mizu)
    try:
        got = ch.recv(30)
        assert type(got).__name__ == "_ShmStrView"
        assert got.dim == (2, 6000)
        assert got.dimnames[0] == ("r1", None)
        assert got.axis_names == ("row", "column")
        assert ch.send(got) is None
        assert ch.recv(30) is True
    finally:
        ch.close()


R_FACTOR_IDENTICAL = r"""
big <- factor(rep(c("b", NA, "a"), 20000L), levels = c("a", "b", "unused"))
vals <- list(
  plain = factor(c("b", "a", NA, "b"), levels = c("a", "b", "unused")),
  ordered = ordered(c("lo", "hi", NA), levels = c("lo", "hi")),
  named = factor(c(first = "x", second = NA, third = "y")),
  named_ordered = ordered(c(p = "lo", p = "hi"), levels = c("lo", "hi")),
  empty = factor(character()),
  one = factor(c(only = "x")),
  big = big,
  big_named = setNames(big, paste0("n", seq_along(big))),
  big_ordered = ordered(rep(c("lo", "hi"), 30000L), levels = c("lo", "hi"))
)
names(vals$named)[2L] <- NA_character_
for (x in vals) {
  mizu::mizu_send(ch, x)
  y <- mizu::mizu_recv(ch, timeout = 30)
  mizu::mizu_send(ch, c(identical(y, x), .Call(mizu:::mizu_zc_view_check, y)))
}
tree <- list(f = vals$big_named, tail = runif(60000L))
mizu::mizu_send(ch, tree)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, tree))
"""


def test_r_origin_factor_identical_echo(r_mizu):
    ch = pymizu.Channel.create(R_FACTOR_IDENTICAL, launcher=r_mizu)
    try:
        seen = {}
        for key in (
            "plain",
            "ordered",
            "named",
            "named_ordered",
            "empty",
            "one",
            "big",
            "big_named",
            "big_ordered",
        ):
            got = ch.recv(30)
            assert type(got) is pymizu.Factor, key
            seen[key] = got
            region = got._view is not None
            assert region is key.startswith("big"), key
            assert ch.send(got) is None
            same, is_view = ch.recv(30)
            assert bool(same), key
            assert bool(is_view) is region, key
        assert list(seen["plain"]) == ["b", "a", None, "b"]
        assert seen["plain"].levels == ("a", "b", "unused")
        assert seen["plain"].codes.tolist() == [1, 0, -1, 1]
        assert seen["ordered"].ordered and not seen["plain"].ordered
        assert seen["named"].names == ("first", None, "third")
        assert seen["named_ordered"].names == ("p", "p")
        assert len(seen["empty"]) == 0 and seen["empty"].levels == ()
        assert seen["one"].names == ("only",)
        big = seen["big_named"]
        assert len(big) == 60000
        assert big[0] == "b" and big[1] is None and big[2] == "a"
        assert big.names[:2] == ("n1", "n2")
        assert big.codes[:3].tolist() == [1, -1, 0]
        assert big._view.flags & 1
        assert big[:3] == pymizu.Factor(
            ["b", None, "a"],
            levels=["a", "b", "unused"],
            names=["n1", "n2", "n3"],
        )
        assert pickle.loads(pickle.dumps(big)) == big
        tree = ch.recv(30)
        leaf = tree["f"]
        assert type(leaf) is pymizu.Factor and leaf._view is not None
        assert leaf == big
        assert ch.send(tree) is None
        assert ch.recv(30) is True
    finally:
        ch.close()


R_FACTOR_FROM_PYTHON = r"""
want <- list(
  factor(c("b", "a", NA), levels = c("a", "b", "unused")),
  ordered(c(p = "lo", q = "hi"), levels = c("lo", "hi")),
  factor(character()),
  setNames(
    factor(rep(c("a", NA, "b"), 20000L), levels = c("a", "b")),
    paste0("n", seq_len(60000L))
  )
)
for (x in want) {
  y <- mizu::mizu_recv(ch, timeout = 30)
  mizu::mizu_send(ch, identical(y, x))
}
"""


def test_python_origin_factor_arrives_identical(r_mizu):
    n = 60000
    values = [
        pymizu.Factor(["b", "a", None], levels=["a", "b", "unused"]),
        pymizu.Factor(
            ["lo", "hi"],
            levels=["lo", "hi"],
            ordered=True,
            names=["p", "q"],
        ),
        pymizu.Factor([]),
        pymizu.Factor.from_codes(
            [(0, -1, 1)[i % 3] for i in range(n)],
            ["a", "b"],
            names=[f"n{i + 1}" for i in range(n)],
        ),
    ]
    ch = pymizu.Channel.create(R_FACTOR_FROM_PYTHON, launcher=r_mizu)
    try:
        for i, f in enumerate(values):
            assert ch.send(f) is None
            assert ch.recv(30) is True, i
    finally:
        ch.close()


def _stale_string_stream(attrs):
    out = bytearray(b"I\x01\x0f\x0b" + (2).to_bytes(8, "little"))
    for value in ("a", "b"):
        out += (1).to_bytes(4, "little") + value.encode()
    out += b"\x0d" + (len(attrs)).to_bytes(8, "little")
    for key, value in attrs:
        out += len(key).to_bytes(4, "little") + key.encode() + value
    return bytes(out)


def test_labeled_string_malformed_stale_streams():
    one_name = (
        b"\x0b" + (1).to_bytes(8, "little") + (1).to_bytes(4, "little") + b"x"
    )
    bad_dim = (
        b"\x07" + (2).to_bytes(8, "little") + (2).to_bytes(4, "little") * 2
    )
    two_names = b"\x0b" + (2).to_bytes(8, "little")
    two_names += (1).to_bytes(4, "little") + b"x"
    two_names += (1).to_bytes(4, "little") + b"y"
    classed = b"\x04" + (9).to_bytes(4, "little") + b"character"
    for attrs in (
        (("names", one_name),),
        (("dim", bad_dim),),
        (("names", two_names), ("class", classed)),
    ):
        with pytest.raises(pymizu.MizuError):
            _pymizu._read_stream(_stale_string_stream(attrs))


def test_py_peer_str_list_same_language():
    # the MIZS tier is foreign-only: a same-language list[str] keeps its
    # pickle identity round-trip, arriving as an exact list
    ch = pymizu.Channel.create("import pymizu\n" + PY_ECHO)
    try:
        xs = [f"s{i}" for i in range(100_000)]
        assert ch.send(xs) is None
        got = ch.recv(30)
        assert type(got) is list and got == xs
    finally:
        ch.close()


def test_str_list_no_cap_peer_copies():
    h, p = foreign_pair(caps=_pymizu.MIZU_PY_CAPS & ~_pymizu.MIZU_CAP_MIZS)
    try:
        xs = [f"s{i}" for i in range(20_000)]
        assert h.send(xs) is None
        got = p.recv(10)
        assert type(got) is list and got == xs
    finally:
        p.close(10)
        h.close(10)


R_MIZS_BALANCE = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, .Call(mizu:::mizu_zc_view_check, x))
mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, .Call(mizu:::mizu_zc_refcount, x)[[1L]])
rm(x)
gc()
mizu::mizu_send(ch, "released")
mizu::mizu_recv(ch, timeout = 30)
"""


def test_py_peer_str_list_retain_balance(r_mizu):
    # producer-side balance: the loan drops at the first reap past the
    # consumer-done, leaving the wrap's floor of one; the consumer's
    # release then recycles the region — the next past-floor send pops
    # the free list (a miss there sweeps the lent ledger)
    ch = pymizu.Channel.create(R_MIZS_BALANCE, launcher=r_mizu)
    try:
        xs = [f"s{i}" for i in range(50_000)]
        assert ch.send(xs) is None
        assert ch.recv(60)  # R's read was a MIZS view
        assert ch.send("ping") is None  # its reap drops the loan
        assert ch.recv(60) == 1  # the settled floor: the wrap
        assert ch.info()["ledger_entries"] == 1  # lent to R's view
        assert ch.recv(60) == "released"
        assert ch.send(xs) is None  # recycles the released region
        assert ch.info()["fl_hits"] >= 1
    finally:
        ch.close()


R_MIZS_ATTRS = r"""
mizu::mizu_send(ch, setNames(paste0("s", 1:30000), paste0("n", 1:30000)))
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_r_peer_attributed_strings_labels(r_mizu):
    # an attributed string vector crosses as MIZS with the attrs blob:
    # labels decode lazily and materialize with the string values
    ch = pymizu.Channel.create(R_MIZS_ATTRS, launcher=r_mizu)
    try:
        got = ch.recv(60)
        assert type(got).__name__ == "_ShmStrView"
        assert got.names == tuple(f"n{i}" for i in range(1, 30001))
        assert got.to_list() == [f"s{i}" for i in range(1, 30001)]
    finally:
        ch.close()


R_MIZH_ECHO = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, .Call(mizu:::mizu_zc_view_check, x))
mizu::mizu_send(ch, x)
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_py_peer_dim_array_zero_copy(r_mizu):
    # an F-order float64 matrix past the floor crosses as one MIZH layout
    # write plus the {dim} blob: R wraps a matrix view (no copy), and the
    # echo hops back by reference (REF) to a read-only F-order view
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZH_ECHO, launcher=r_mizu)
    try:
        a = np.arange(1024 * 1024, dtype=np.float64).reshape(
            (1024, 1024), order="F"
        )
        assert ch.send(a) is None
        assert ch.recv(60)  # R's read was a MIZH view
        back = ch.recv(60)
        assert back.shape == (1024, 1024)
        assert back.flags.f_contiguous and not back.flags.writeable
        assert np.array_equal(back, a)
    finally:
        ch.close()


R_MIZH_DTYPES = r"""
# rm/gc ahead of each reply: the next send must not stage while this
# view's loan is outstanding, or a spill miss trips the Linux-only churn
# fallback and the payload copy-tiers (values exact, view check fails)
x <- mizu::mizu_recv(ch, timeout = 60)
out <- c(.Call(mizu:::mizu_zc_view_check, x),
         identical(x, matrix((1:60000) * 1.0 - 1, 200, 300)))
rm(x); gc()
mizu::mizu_send(ch, out)
x <- mizu::mizu_recv(ch, timeout = 60)
out <- c(.Call(mizu:::mizu_zc_view_check, x),
         identical(x, matrix(0:59999, 200, 300)))
rm(x); gc()
mizu::mizu_send(ch, out)
x <- mizu::mizu_recv(ch, timeout = 60)
out <- c(.Call(mizu:::mizu_zc_view_check, x),
         identical(x, { m <- bit64::as.integer64(0:19999)
                        dim(m) <- c(100L, 200L); m }),
         class(x) == "integer64")
rm(x); gc()
mizu::mizu_send(ch, out)
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, c(.Call(mizu:::mizu_zc_view_check, x),
                      identical(x, matrix(complex(real = 0:19999,
                                                  imaginary = 1), 100, 200))))
"""


def test_py_peer_dim_array_dtypes(r_mizu):
    # value exactness per dtype, each past the floor and view-wrapped at
    # R: the Fortran-order identity (a[i, j] lands m[i, j]); the int64
    # row's blob is {dim} alone (the i64-mat form), the wire type carries
    # the integer64 class
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZH_DTYPES, launcher=r_mizu)
    try:
        assert (
            ch.send(
                np.arange(60000, dtype=np.float64).reshape(
                    (200, 300), order="F"
                )
            )
            is None
        )
        assert ch.recv(60).tolist() == [1, 1]
        assert (
            ch.send(
                np.arange(60000, dtype=np.int32).reshape((200, 300), order="F")
            )
            is None
        )
        assert ch.recv(60).tolist() == [1, 1]
        assert (
            ch.send(
                np.arange(20000, dtype=np.int64).reshape((100, 200), order="F")
            )
            is None
        )
        assert ch.recv(60).tolist() == [1, 1, 1]
        assert (
            ch.send(
                (np.arange(20000) + 1j)
                .astype(np.complex128)
                .reshape((100, 200), order="F")
            )
            is None
        )
        assert ch.recv(60).tolist() == [1, 1]
    finally:
        ch.close()


R_MIZH_GATHER = r"""
# rm/gc ahead of each reply: the next send must not stage while this
# view's loan is outstanding, or a spill miss trips the Linux-only churn
# fallback and the payload copy-tiers (values exact, view check fails)
x <- mizu::mizu_recv(ch, timeout = 60)
out <- c(.Call(mizu:::mizu_zc_view_check, x),
         identical(x, t(matrix((1:(600*800)) * 1.0 - 1, 800, 600))))
rm(x); gc()
mizu::mizu_send(ch, out)
x <- mizu::mizu_recv(ch, timeout = 60)
out <- c(.Call(mizu:::mizu_zc_view_check, x),
         identical(x, matrix((1:(600*800)) * 1.0 - 1, 800, 600)))
rm(x); gc()
mizu::mizu_send(ch, out)
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, c(.Call(mizu:::mizu_zc_view_check, x),
                      identical(x, t(matrix((1:(1200*1600)) * 1.0 - 1,
                                            1600, 1200))[
                                        seq(1, 1200, 2), seq(1, 1600, 2)])))
"""


def test_py_peer_dim_array_gather_zero_copy(r_mizu):
    # a C-order or strided array past the floor crosses as one MIZH layout
    # write: the shared gather writes the F-order flat the 'I' writer
    # would emit, so R wraps a matrix view (no copy, no transpose) and
    # the value is exact
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZH_GATHER, launcher=r_mizu)
    try:
        assert (
            ch.send(np.arange(600 * 800, dtype=np.float64).reshape(600, 800))
            is None
        )  # C-order
        assert ch.recv(60).tolist() == [1, 1]
        assert (
            ch.send(
                np.asfortranarray(
                    np.arange(600 * 800, dtype=np.float64).reshape(600, 800)
                ).T
            )
            is None
        )  # C-order by construction (a.T)
        assert ch.recv(60).tolist() == [1, 1]
        assert (
            ch.send(
                np.asfortranarray(
                    np.arange(1200 * 1600, dtype=np.float64).reshape(
                        1200, 1600
                    )
                )[::2, ::2]
            )
            is None
        )
        assert ch.recv(60).tolist() == [1, 1]
    finally:
        ch.close()


R_MIZH_1D_STRIDED = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, c(.Call(mizu:::mizu_zc_view_check, x),
                      identical(x, bit64::as.integer64(seq(0, 199998, 2)))))
"""


def test_py_peer_1d_strided_zero_copy(r_mizu):
    # a 1-D strided view past the floor: a bare MIZH root (no blob), the
    # gather writing the elements in order — R wraps an integer64 view
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZH_1D_STRIDED, launcher=r_mizu)
    try:
        assert ch.send(np.arange(200000, dtype=np.int64)[::2]) is None
        assert ch.recv(60).tolist() == [1, 1]
    finally:
        ch.close()


R_MIZH_TEMPORAL = r"""
# rm/gc ahead of each reply: the churn discipline (see R_MIZH_DTYPES)
x <- mizu::mizu_recv(ch, timeout = 60)
out <- c(.Call(mizu:::mizu_zc_view_check, x),
         identical(x, .POSIXct(as.double(1700000000:1700099999),
                               tz = "UTC")))
rm(x); gc()
mizu::mizu_send(ch, out)
x <- mizu::mizu_recv(ch, timeout = 60)
out <- c(.Call(mizu:::mizu_zc_view_check, x),
         identical(x, { v <- as.double(1700000000:1700099999)
                        v[seq(8, 100000, 13)] <- NA
                       .POSIXct(v, tz = "UTC") }))
rm(x); gc()
mizu::mizu_send(ch, out)
x <- mizu::mizu_recv(ch, timeout = 60)
out <- c(.Call(mizu:::mizu_zc_view_check, x),
         identical(x, as.Date("2022-03-21") + 0:99999))
rm(x); gc()
mizu::mizu_send(ch, out)
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, c(.Call(mizu:::mizu_zc_view_check, x),
                      identical(x, as.difftime(as.double(90:100089),
                                               units = "secs"))))
"""


def test_py_peer_temporal_zero_copy(r_mizu):
    # a datetime64 / timedelta64 array past the floor: one MIZH REAL
    # layout write plus the class blob — R wraps a POSIXct / Date /
    # difftime view, value-identical to the 'I' copy (NaT as NA)
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZH_TEMPORAL, launcher=r_mizu)
    try:
        assert (
            ch.send(
                np.arange(
                    np.datetime64(1700000000, "s"),
                    np.datetime64(1700100000, "s"),
                )
            )
            is None
        )
        assert ch.recv(60).tolist() == [1, 1]
        p = np.arange(
            np.datetime64(1700000000, "s"), np.datetime64(1700100000, "s")
        )
        p[7::13] = "NaT"
        assert ch.send(p) is None
        assert ch.recv(60).tolist() == [1, 1]
        d = np.arange(
            np.datetime64("2022-03-21"),
            np.datetime64("2022-03-21") + np.timedelta64(100000, "D"),
            dtype="datetime64[D]",
        )
        assert ch.send(d) is None
        assert ch.recv(60).tolist() == [1, 1]
        assert (
            ch.send(
                np.arange(np.timedelta64(90, "s"), np.timedelta64(100090, "s"))
            )
            is None
        )
        assert ch.recv(60).tolist() == [1, 1]
    finally:
        ch.close()


R_MIZH_TEMPORAL_SMALL = r"""
x <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, c(!.Call(mizu:::mizu_zc_view_check, x),
                      identical(x, .POSIXct(c(1700000000, NA), tz = "UTC"))))
"""


def test_py_peer_temporal_below_floor_copies(r_mizu):
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZH_TEMPORAL_SMALL, launcher=r_mizu)
    try:
        assert (
            ch.send(np.array([1700000000, "NaT"], dtype="datetime64[s]"))
            is None
        )
        assert ch.recv(30).tolist() == [1, 1]
    finally:
        ch.close()


R_MIZL_TREE = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, c(.Call(mizu:::mizu_zc_view_check, x),
  identical(x, list(
    a = as.list(0:9999),
    b = c("x", "y", NA, ""),
    c = list(d = 1.5),
    e = t(matrix((1:60000) * 1.0 - 1, 300, 200)),
    f = .POSIXct(as.double(1700000000:1700099999), tz = "UTC"),
    g = list(TRUE, 1L, 2.5, 1 + 2i, as.raw(0x2a), "s",
             bit64::as.integer64(1099511627776),
             bit64::as.integer64(NA))
  ))))
"""


def test_py_peer_tree_zero_copy(r_mizu):
    # a nested dict/list tree past the floor crosses as one MIZL region:
    # R wraps an ALTLIST view, value-identical after materialization —
    # string vectors as MIZS leaves (None as NA), scalar leaves in the
    # 'I' codec's wire types (int64 past the int32 range, -2^63 as the
    # integer64 NA), buffers and temporals as attributed MIZH leaves
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZL_TREE, launcher=r_mizu)
    try:
        assert (
            ch.send(
                {
                    "a": list(range(10000)),
                    "b": ["x", "y", None, ""],
                    "c": {"d": 1.5},
                    "e": np.arange(60000, dtype=np.float64).reshape(200, 300),
                    "f": np.arange(
                        np.datetime64(1700000000, "s"),
                        np.datetime64(1700100000, "s"),
                    ),
                    "g": [True, 1, 2.5, 1 + 2j, b"\x2a", "s", 2**40, -(2**63)],
                }
            )
            is None
        )
        assert ch.recv(60).tolist() == [1, 1]
    finally:
        ch.close()


R_MIZL_TREE_SMALL = r"""
x <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, c(!.Call(mizu:::mizu_zc_view_check, x),
                      identical(x, list(k = list(1L, 2L, 3L)))))
"""


def test_py_peer_tree_below_floor_copies(r_mizu):
    ch = pymizu.Channel.create(R_MIZL_TREE_SMALL, launcher=r_mizu)
    try:
        assert ch.send({"k": [1, 2, 3]}) is None
        assert ch.recv(30).tolist() == [1, 1]
    finally:
        ch.close()


R_MIZL_REMOTE_LEAF = r"""
x <- as.numeric(seq_len(200000))
mizu::mizu_send(ch, x)
s <- rep(c("alpha", "beta"), 10000)
mizu::mizu_send(ch, s)
y <- mizu::mizu_recv(ch, timeout = 60)
el <- y[["k"]]
sv <- y[["s"]]
mizu::mizu_send(ch, c(.Call(mizu:::mizu_zc_view_check, y),
  .Call(mizu:::mizu_zc_view_check, el),
  .Call(mizu:::mizu_zc_view_check, sv),
  .Call(mizu:::mizu_zc_refcount, el)[[2L]] %% 2L == 1L,
  .Call(mizu:::mizu_zc_refcount, sv)[[2L]] %% 2L == 1L,
  identical(el, x),
  identical(sv, s),
  identical(y[["v"]], as.list(0:9999))))
"""


def test_py_peer_tree_remote_leaf(r_mizu):
    # a received view nested in a tree crosses as a remote leaf
    # (directory tag 33): R resolves a view over its own region, the
    # write having set REFHELD — an atomic and a string reference, the
    # tree's local leaves alongside
    ch = pymizu.Channel.create(R_MIZL_REMOTE_LEAF, launcher=r_mizu)
    try:
        x = ch.recv(60)
        s = ch.recv(60)
        assert pymizu._pymizu._view_check(x)
        assert type(s).__name__ == "_ShmStrView"
        assert ch.send({"k": x, "s": s, "v": list(range(10000))}) is None
        assert ch.recv(60).tolist() == [1] * 8
    finally:
        ch.close()


R_PATH_VIEWS = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, x[[1]])
mizu::mizu_send(ch, x[[2]][[2]])
mizu::mizu_send(ch, x[[3]])
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_r_peer_path_view_resolves(r_mizu):
    # an element view's identifier is a path: x[[1]] and the nested
    # x[[2]][[2]] re-sent top-level resolve off the terminal directory
    # entry — views over the tree region, values exact
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_PATH_VIEWS, launcher=r_mizu)
    try:
        big = np.arange(10000)
        assert ch.send([big + 1, [big + 2, big + 3], ["q"] * 10]) is None
        e1, e2, e3 = ch.recv(30), ch.recv(30), ch.recv(30)
        assert type(e1.base).__name__ == "_ShmView"
        assert np.array_equal(np.asarray(e1), big + 1)
        assert np.array_equal(np.asarray(e2), big + 3)
        assert type(e3).__name__ == "_ShmStrView"
        assert e3.to_list()[:3] == ["q", "q", "q"]
    finally:
        ch.close()


R_MIZL_VIEW_TREE_COPIES = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, list(x, seq_len(20000) + 0L))
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_r_peer_view_tree_copies(r_mizu):
    # mizu's foreign tree gate rejects a view element (its remote leaves
    # are the frame gate's, covered there): the tree takes the 'I' copy,
    # values exact — pymizu's writer has no such restriction
    np = pytest.importorskip("numpy")
    big = np.arange(200000, dtype=np.float64)
    ch = pymizu.Channel.create(R_MIZL_VIEW_TREE_COPIES, launcher=r_mizu)
    try:
        assert ch.send(big) is None
        got = ch.recv(60)
        assert len(got) == 2
        assert not pymizu._pymizu._view_check(got[0])
        assert np.array_equal(np.asarray(got[0]), big)
        assert [v.item() for v in got[1][:3]] == [1, 2, 3]
    finally:
        ch.close()


R_TREE_REF_RELAY = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, x)
y <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, y)
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_r_peer_tree_remote_leaf_resolve(r_mizu):
    # pymizu's writer emits a remote leaf for a view element (mizu's own
    # tree gate rejects them, so the producer here is pymizu): the tree
    # region comes back whole by REF and the read resolves the remote
    # leaf onto the referenced region — no copy of either payload
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_TREE_REF_RELAY, launcher=r_mizu)
    try:
        ch.send(np.arange(100000, dtype=np.float64) + 3)
        v = ch.recv(30)
        assert type(v.base).__name__ == "_ShmView"
        big = np.arange(200000, dtype=np.float64)
        assert ch.send([v, big]) is None
        got = ch.recv(60)
        assert type(got[0].base).__name__ == "_ShmView"
        assert np.array_equal(np.asarray(got[0]), np.asarray(v))
        assert type(got[1].base).__name__ == "_ShmView"
        assert np.array_equal(np.asarray(got[1]), big)
    finally:
        ch.close()


R_MIZH_3D = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, c(.Call(mizu:::mizu_zc_view_check, x),
                      identical(x, array(0:23999, c(20L, 30L, 40L)))))
"""


def test_py_peer_dim_array_3d(r_mizu):
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZH_3D, launcher=r_mizu)
    try:
        assert (
            ch.send(
                np.arange(24000, dtype=np.int32).reshape(
                    (20, 30, 40), order="F"
                )
            )
            is None
        )
        assert ch.recv(60).tolist() == [1, 1]
    finally:
        ch.close()


R_MIZH_SMALL = r"""
x <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, c(!.Call(mizu:::mizu_zc_view_check, x),
                      identical(x, matrix((1:64) * 1.0 - 1, 8, 8))))
"""


def test_py_peer_dim_array_below_floor_copies(r_mizu):
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZH_SMALL, launcher=r_mizu)
    try:
        assert (
            ch.send(np.arange(64, dtype=np.float64).reshape((8, 8), order="F"))
            is None
        )
        assert ch.recv(30).tolist() == [1, 1]
    finally:
        ch.close()


def test_py_peer_dim_array_same_language():
    # the MIZH dim tier is foreign-only: a same-language F-order array
    # keeps its pickle identity round-trip, arriving an owned ndarray
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create("import pymizu\n" + PY_ECHO)
    try:
        a = np.arange(1024 * 1024, dtype=np.float64).reshape(
            (1024, 1024), order="F"
        )
        assert ch.send(a) is None
        got = ch.recv(30)
        assert type(got) is np.ndarray
        assert got.shape == a.shape and np.array_equal(got, a)
    finally:
        ch.close()


def test_dim_array_no_cap_peer_copies():
    np = pytest.importorskip("numpy")
    h, p = foreign_pair(caps=_pymizu.MIZU_PY_CAPS & ~_pymizu.MIZU_CAP_ATTRS)
    try:
        a = np.arange(1024 * 1024, dtype=np.float64).reshape(
            (1024, 1024), order="F"
        )
        assert h.send(a) is None
        got = p.recv(10)
        assert type(got) is np.ndarray
        assert got.shape == a.shape and np.array_equal(got, a)
    finally:
        p.close(10)
        h.close(10)


R_MIZH_BALANCE = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, .Call(mizu:::mizu_zc_view_check, x))
mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, .Call(mizu:::mizu_zc_refcount, x)[[1L]])
rm(x)
gc()
mizu::mizu_send(ch, "released")
mizu::mizu_recv(ch, timeout = 30)
"""


def test_py_peer_dim_array_retain_balance(r_mizu):
    # producer-side balance (the MIZS pattern): the loan drops at the
    # first reap past the consumer-done, leaving the wrap's floor of one;
    # the consumer's release then recycles the region
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_MIZH_BALANCE, launcher=r_mizu)
    try:
        a = np.arange(200 * 300, dtype=np.float64).reshape(
            (200, 300), order="F"
        )
        assert ch.send(a) is None
        assert ch.recv(60)  # R's read was a MIZH view
        assert ch.send("ping") is None
        assert ch.recv(60) == 1
        assert ch.info()["ledger_entries"] == 1
        assert ch.recv(60) == "released"
        assert ch.send(a) is None
        assert ch.info()["fl_hits"] >= 1
    finally:
        ch.close()


def test_r_peer_latin1_string(r_mizu):
    # a latin1-marked string scalar translates to the Unicode scalar;
    # CE_BYTES and invalid native marks decline at the R send instead
    src = r"""
x <- rawToChar(as.raw(0xe9)); Encoding(x) <- "latin1"
mizu::mizu_send(ch, x)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        assert ch.recv(60) == "é"
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_copied_read_na_rules(r_mizu):
    # the copied-read rule: a foreign INT with NAs reads float64
    # with NA_real_-payload NaNs on the raw tiers; LGL reads bool_ when
    # NA-free, int32 with the sentinel otherwise; the zero-copy view stays
    # int32 on the raw page buffer
    np = pytest.importorskip("numpy")
    src = """
mizu::mizu_send(ch, c(1L, NA_integer_, 3L))                    # RAWVEC
x <- rep(1:100, length.out = 30000); x[5] <- NA_integer_       # arena
mizu::mizu_send(ch, x)
v <- rep(1:100, length.out = 1e6); v[7] <- NA_integer_         # the view
mizu::mizu_send(ch, v)
mizu::mizu_send(ch, c(TRUE, FALSE, TRUE))
mizu::mizu_send(ch, c(TRUE, NA, FALSE))
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        a = ch.recv(30)
        assert a.dtype == np.float64
        assert a[0] == 1 and np.isnan(a[1]) and a[2] == 3
        e = ch.recv(30)
        assert e.dtype == np.float64
        assert np.where(np.isnan(e))[0].tolist() == [4]
        f = ch.recv(30)
        assert f.dtype == np.int32 and not f.flags.writeable
        assert np.where(f == -(2**31))[0].tolist() == [6]
        b = ch.recv(30)
        assert b.dtype == np.bool_ and list(b) == [True, False, True]
        c = ch.recv(30)
        assert c.dtype == np.int32 and list(c) == [1, -(2**31), 0]
    finally:
        ch.close()


def test_r_peer_view_arrow_na_rules(r_mizu):
    # every Arrow export of LGL is Arrow bool with a validity bitmap
    # (the bit-pack built at export); INT exports int32 with a validity
    # bitmap, built lazily off the sentinels on a pre-section region
    pa = pytest.importorskip("pyarrow")
    src = """
hits <- mizu::mizu_channel_info(ch)$fl_hits
send <- function(x) {
  mizu::mizu_send(ch, x)
  mizu::mizu_recv(ch, timeout = 30)
}
l <- rep(c(TRUE, FALSE, NA), length.out = 1e6)
send(l)
cl <- rep(c(TRUE, FALSE), length.out = 1e6)
send(cl)
i <- rep(1:100, length.out = 1e6); i[3] <- NA_integer_
send(i)
mizu::mizu_send(ch, mizu::mizu_channel_info(ch)$fl_hits - hits)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)

    def check(arr, want_type, null_count, head):
        assert arr.type == want_type and arr.null_count == null_count
        assert arr.slice(0, len(head)).to_pylist() == head

    try:
        export_then_ack(
            ch,
            ch.recv(30).base,
            pa.array,
            lambda arr: check(
                arr, pa.bool_(), 333333, [True, False, None, True]
            ),
        )
        export_then_ack(
            ch,
            ch.recv(30).base,
            pa.array,
            lambda arr: check(arr, pa.bool_(), 0, [True, False, True]),
        )
        export_then_ack(
            ch,
            ch.recv(30).base,
            pa.array,
            lambda arr: check(arr, pa.int32(), 1, [1, 2, None, 4]),
        )
        # both later stages recycled the region released before their ack
        assert ch.recv(30) == 2
    finally:
        ch.close()


def test_r_peer_view_to_numpy(r_mizu):
    # _ShmView.to_numpy(): the copied-read rule over views, with
    # NA-freeness read off the region's validity section before any scan
    # ({0, 0} pre-section regions here — the fallback scan, cached)
    np = pytest.importorskip("numpy")
    src = """
send <- function(x) {
  mizu::mizu_send(ch, x)
  mizu::mizu_recv(ch, timeout = 30)
}
l <- rep(c(TRUE, FALSE, NA), length.out = 1e6)
send(l)
cl <- rep(c(TRUE, FALSE), length.out = 1e6)
send(cl)
i <- rep(1:100, length.out = 1e6); i[3] <- NA_integer_
send(i)
ci <- rep(1:100, length.out = 1e6)
send(ci)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)

    def check(arr, dtype, head, writeable=False):
        assert arr.dtype == dtype and arr.flags.writeable == writeable
        assert list(arr[: len(head)]) == head

    def check_int_na(arr):
        check(arr, np.float64, [1.0], True)
        assert np.isnan(arr[2]) and arr[3] == 4

    def check_clean_int(arr):
        check(arr, np.int32, [1])
        assert arr[-1] == 100

    try:
        export_then_ack(
            ch,
            ch.recv(30).base,
            lambda view: view.to_numpy(),
            lambda arr: check(arr, np.int32, [1, 0, -(2**31)]),
        )
        export_then_ack(
            ch,
            ch.recv(30).base,
            lambda view: view.to_numpy(),
            lambda arr: check(arr, np.bool_, [True, False, True], True),
        )
        export_then_ack(
            ch,
            ch.recv(30).base,
            lambda view: view.to_numpy(),
            check_int_na,
        )
        export_then_ack(
            ch,
            ch.recv(30).base,
            lambda view: view.to_numpy(),
            check_clean_int,
        )
    finally:
        ch.close()


def test_r_peer_view_to_numpy_na_verdict_cached(r_mizu):
    # the fallback scan's NA verdict is cached on the view: a second
    # to_numpy() reads it (no rescan) and hands the view back
    np = pytest.importorskip("numpy")
    src = """
x <- rep(c(TRUE, FALSE, NA), length.out = 1e6)
mizu::mizu_send(ch, x)
mizu::mizu_recv(ch, timeout = 30)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        v = ch.recv(30).base
        a = v.to_numpy()
        assert a.dtype == np.int32 and list(a[:3]) == [1, 0, -(2**31)]
        b = v.to_numpy()
        assert b.dtype == np.int32 and list(b[:3]) == [1, 0, -(2**31)]
        del a, b
        ch.send(b"")
    finally:
        ch.close()


R_INT64_NA = r"""
x <- bit64::as.integer64(c(1, NA, 3))
x <- rep(x, length.out = 1e6)
mizu::mizu_send(ch, x)
mizu::mizu_recv(ch, timeout = 30)
"""


def test_r_peer_int64_view_to_numpy_na_warns(r_mizu):
    # an int64 view's NA verdict warns at to_numpy (the view reads the
    # sentinel as -2^63; .to_arrow() is the NA-honest accessor)
    np = pytest.importorskip("numpy")
    if (
        subprocess.run(
            [
                RSCRIPT,
                "-e",
                "if (!length(find.package('bit64', quiet = TRUE))) "
                "quit('no', 1)",
            ],
            capture_output=True,
        ).returncode
        != 0
    ):
        pytest.skip("R bit64 package not available")
    ch = pymizu.Channel.create(R_INT64_NA, launcher=r_mizu)
    try:
        v = ch.recv(30).base
        assert memoryview(v).format == "q"
        with pytest.warns(UserWarning, match="NA values"):
            out = v.to_numpy()
        assert out.dtype == np.int64
        assert out[0] == 1 and out[1] == -(2**63) and out[2] == 3
        del out
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_tree_leaf_arrow_na_free(r_mizu):
    # an NA-free leaf view exports to Arrow with no nulls: the validity
    # scan-build finds the leaf clean (no bitmap claim rides the tree)
    pa = pytest.importorskip("pyarrow")
    src = r"""
x <- list(rep(c(TRUE, FALSE), length.out = 3e4), 1:10)
mizu::mizu_send(ch, x)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        tree = ch.recv(30)
        arr = pa.array(tree[0].base)
        assert arr.type == pa.bool_() and arr.null_count == 0
        assert arr.slice(0, 3).to_pylist() == [True, False, True]
        del arr
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_view_element_ref_path(r_mizu):
    # an element view re-sent top-level crosses as a REF naming the path
    # (region[i]): the resolve walks the tree off the shared pages
    np = pytest.importorskip("numpy")
    src = r"""
v <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, v[[2]])
mizu::mizu_recv(ch, timeout = 30)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    payload = [
        np.arange(30000, dtype=np.float64),
        np.arange(1, 30001, dtype=np.float64) * 2,
    ]
    try:
        assert ch.send(payload) is None
        got = ch.recv(30)
        assert isinstance(got, np.ndarray)
        assert type(got.base).__name__ == "_ShmView"
        assert np.array_equal(got, payload[1])
        pa = pytest.importorskip("pyarrow")
        arr = pa.array(got.base)
        assert arr.type == pa.float64() and arr.null_count == 0
        assert len(arr) == 30000
        del arr
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_frame_remote_column_path(r_mizu):
    # a data.frame column that is itself a view of a tree element crosses
    # as a remote leaf naming the path: the column resolves off the
    # referenced region, no bytes moving. The bulk column carries the
    # frame past the zero-copy floor (a remote leaf's span never does).
    np = pytest.importorskip("numpy")
    src = r"""
v <- mizu::mizu_recv(ch, timeout = 30)
df <- data.frame(c = v[[2]], d = runif(30000))
mizu::mizu_send(ch, df)
df <- data.frame(c = v[[1]][[2]], d = runif(30000))
mizu::mizu_send(ch, df)
mizu::mizu_recv(ch, timeout = 30)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    payload = [
        [
            np.zeros(10, dtype=np.float64),
            np.arange(1, 30001, dtype=np.float64) * 2,
        ],
        np.arange(30000, dtype=np.float64),
    ]
    try:
        assert ch.send(payload) is None
        # the one-hop path: region[2]
        f = ch.recv(30)
        assert isinstance(f, pymizu.Frame)
        col = f.to_dict()["c"]
        assert type(col.base).__name__ == "_ShmView"
        assert np.array_equal(np.asarray(col), payload[1])
        # the two-hop path: region[1,2]
        f = ch.recv(30)
        assert isinstance(f, pymizu.Frame)
        col = f.to_dict()["c"]
        assert type(col.base).__name__ == "_ShmView"
        assert np.array_equal(np.asarray(col), payload[0][1])
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_view_to_arrow(r_mizu):
    # .to_arrow() re-exposes the __arrow_c_array__ export: LGL is
    # Arrow bool, INT64 carries its validity bitmap
    pa = pytest.importorskip("pyarrow")
    src = """
l <- rep(c(TRUE, FALSE, NA), length.out = 1e6)
mizu::mizu_send(ch, l)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        arr = pa.Array._import_from_c_capsule(*ch.recv(30).base.to_arrow())
        assert arr.type == pa.bool_() and arr.null_count == 333333
        assert arr.slice(0, 3).to_pylist() == [True, False, None]
    finally:
        ch.close()


def test_py_peer_stamped_region_to_numpy():
    # pymizu stamps its own buffer stages known-NA-free ({0, -1}): a
    # genuine -2^31 in a Python int32 survives to_numpy as a value — the
    # section settles the verdict, no scan, no conversion
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create("import pymizu\n" + PY_ECHO)
    try:
        a = np.arange(200000, dtype=np.int32)
        a[5] = -(2**31)
        assert ch.send(a) is None
        back = ch.recv(30)  # the echo REFs the region back
        out = back.base.to_numpy()
        assert out.dtype == np.int32 and out[5] == -(2**31)
        assert np.shares_memory(out, back)
    finally:
        ch.close()


def test_r_peer_int64_na_warns(r_mizu):
    # int64 keeps its dtype and warns on a detected INT64_MIN (the
    # warn-only rule), naming .to_arrow() as the NA-honest accessor
    np = pytest.importorskip("numpy")
    src = r"""
fromle <- function(r) readBin(r, "double", size = 8L, endian = "little",
                              n = length(r) %/% 8L)
v <- structure(fromle(as.raw(c(0, 0, 0, 0, 0, 0, 0, 0x80,
                               7, 0, 0, 0, 0, 0, 0, 0))),
               class = "integer64")
mizu::mizu_send(ch, v)
w <- structure(fromle(as.raw(c(1, 0, 0, 0, 0, 0, 0, 0,
                               2, 0, 0, 0, 0, 0, 0, 0))),
               class = "integer64")
mizu::mizu_send(ch, w)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        with pytest.warns(UserWarning, match="to_arrow"):
            a = ch.recv(30)
        assert a.dtype == np.int64 and list(a) == [-(2**63), 7]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            b = ch.recv(30)
        assert list(b) == [1, 2]
    finally:
        ch.close()


def test_r_peer_int64_na_warn_error_consumes(r_mizu):
    # warnings-as-errors against the int64 copy's NA scan: the recv
    # fails on the warning, the slot consumed behind it (never wedged)
    src = r"""
fromle <- function(r) readBin(r, "double", size = 8L, endian = "little",
                              n = length(r) %/% 8L)
x <- structure(fromle(as.raw(c(0, 0, 0, 0, 0, 0, 0xf0, 0x3f,
                               0, 0, 0, 0, 0, 0, 0, 0x80,
                               0, 0, 0, 0, 0, 0, 0x08, 0x40))),
               class = "integer64")
mizu::mizu_send(ch, x)
mizu::mizu_send(ch, 42)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(UserWarning, match="to_arrow"):
                ch.recv(30)
        assert ch.recv(30) == 42
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_view_arrow_lazy_bitmap_tail(r_mizu):
    # the lazy validity build masks the tail byte's unused bits: an INT
    # with NA at a length that is not a multiple of 8
    pa = pytest.importorskip("pyarrow")
    src = r"""
i <- rep(1:100, length.out = 99999); i[3] <- NA_integer_
mizu::mizu_send(ch, i)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        a = pa.array(ch.recv(30).base)
        assert a.type == pa.int32() and a.null_count == 1
        assert a.slice(0, 4).to_pylist() == [1, 2, None, 4]
        del a
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_frame_column_arrow_lazy_bitmap(r_mizu):
    # a frame's borrowed column view with NA builds its validity bitmap
    # off the sentinels at export (the {0, 0} claim)
    pa = pytest.importorskip("pyarrow")
    src = r"""
mizu::mizu_send(ch, data.frame(i = c(1L, NA, 3:40000), x = as.double(1:40000)))
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        col = ch.recv(30).to_dict()["i"]
        a = pa.array(col.base)
        assert a.type == pa.int32() and a.null_count == 1
        assert a.slice(0, 3).to_pylist() == [1, None, 3]
        del a, col
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_lgl_view_to_numpy_clean_twice(r_mizu):
    # an NA-free LGL view: the first to_numpy() scans and caches the
    # clean verdict, the second takes the cached branch's plain loop
    np = pytest.importorskip("numpy")
    src = r"""
l <- rep(c(TRUE, FALSE), length.out = 99999)
mizu::mizu_send(ch, l)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        view = ch.recv(30).base
        a = view.to_numpy()
        b = view.to_numpy()
        assert a.dtype == np.bool_ and b.dtype == np.bool_
        assert a[:2].tolist() == [True, False]
        assert b[:2].tolist() == [True, False]
        del a, b
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_int64_frame_column_to_numpy(r_mizu):
    # an int64 frame column with NA: the borrowed view's to_numpy()
    # warns off the leaf's own claim, and raises under warnings-as-errors
    np = pytest.importorskip("numpy")
    if (
        subprocess.run(
            [
                RSCRIPT,
                "-e",
                "if (!length(find.package('bit64', quiet = TRUE))) "
                "quit('no', 1)",
            ],
            capture_output=True,
        ).returncode
        != 0
    ):
        pytest.skip("R bit64 package not available")
    src = r"""
mizu::mizu_send(ch, data.frame(u = bit64::as.integer64(c(1, NA, 3:40000))))
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(30)
        view = f.to_dict()["u"].base
        with pytest.warns(UserWarning, match="int64 view carries NA"):
            out = view.to_numpy()
        assert out.dtype == np.int64 and out[1] == -(2**63)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(UserWarning):
                view.to_numpy()
        del f, out
        ch.send(b"")
    finally:
        ch.close()


R_TREE_ELEMENT_VIEWS = r"""
mizu::mizu_send(ch, list(v = rep(1.5, 100000), s = rep(c("x", "y"), 50000)))
v <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, identical(v, rep(1.5, 100000)))
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, identical(x$a, rep(c("x", "y"), 50000)))
mizu::mizu_recv(ch, timeout = 60)
"""


def test_r_peer_tree_element_views_resend(r_mizu):
    # a tree-borrowed element view is not REF-able (its loan anchors it
    # to the tree's region): the numeric view re-sends by value, not by
    # reference; the borrowed string leaf exports to Arrow, and nested
    # in a foreign tree it materializes into the labeled-string copy form
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    ch = pymizu.Channel.create(R_TREE_ELEMENT_VIEWS, launcher=r_mizu)
    try:
        got = ch.recv(60)
        view = got["v"].base
        sview = got["s"]
        arr = pa.array(sview)
        assert arr.to_pylist()[:3] == ["x", "y", "x"]
        del arr
        assert not pymizu._pymizu._view_check(view)
        assert ch.send(view) is None
        assert ch.recv(60) is True
        big = np.arange(200000, dtype=np.float64)
        assert ch.send({"a": sview, "b": big}) is None
        assert ch.recv(60) is True
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_frame_task_arg_str64(r_mizu):
    # an R character column arrives as the STR64 block: re-staged as a
    # pool task argument it walks the FRAMEREF size gate's per-kind sums
    src = r"""
mizu::mizu_send(ch, data.frame(s = c("a", NA, paste0("s", 3:40000))))
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(30)
        with pymizu.Pool.create(1) as pool:
            report = pool.submit(frames_report, f).collect(timeout=10)
        _, head = report[0]
        assert head["s"] == ["a", None, "s3"]
        ch.send(b"")
    finally:
        ch.close()


REMOTE_FRAME_N = 300_000
R_FRAME_REMOTE_COLUMNS = rf"""
r <- mizu::mizu_recv(ch, timeout = 60)
z <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, data.frame(r = r, z = z, x = runif({REMOTE_FRAME_N})))
mizu::mizu_recv(ch, timeout = 60)
"""


def test_r_peer_view_arrow_export_na_section(r_mizu):
    # an R vector with NAs arrives with a validity section: the view's
    # Arrow export maps the section as the bitmap (NA -> Arrow null)
    pa = pytest.importorskip("pyarrow")
    src = r"""
mizu::mizu_recv(ch, timeout = 60)
x <- runif(2e5)
x[10000] <- NA
mizu::mizu_send(ch, x)
y <- rep(TRUE, 200001)
y[10000] <- NA
mizu::mizu_send(ch, y)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        ch.send(b"")
        for want_type in (pa.float64(), pa.bool_()):
            arr = ch.recv(30)
            view = _exporter(arr)
            assert view is not None  # a view, not a copy
            a = pa.array(view)
            assert a.type == want_type and a.null_count == 1
            assert a[9999].as_py() is None
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_tree_leaf_view_arrow_export(r_mizu):
    # a list-tree element with NAs arrives as a borrowed leaf view with
    # the no-claim verdict: the Arrow export builds the bitmap lazily
    pa = pytest.importorskip("pyarrow")
    src = r"""
x <- runif(2e5)
x[10000] <- NA
mizu::mizu_send(ch, list(x, rep("s", 100000)))
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        back = ch.recv(30)
        view = _exporter(back[0])
        assert view is not None  # a borrowed leaf view, not a copy
        assert pa.array(view).null_count == 1
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_frame_arrow_export_lazy_bitmap(r_mizu):
    # an R frame column's {0, 0} claim: the frame's Arrow stream export
    # scans the sentinels and builds the column's bitmap lazily
    pa = pytest.importorskip("pyarrow")
    src = r"""
mizu::mizu_send(ch, data.frame(i = c(1L, NA, 3:40000), x = as.double(1:40000)))
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(30)
        t = pa.RecordBatchStreamReader.from_stream(f).read_all()
        assert t.column("i").null_count == 1
        assert t.column("i").slice(0, 3).to_pylist() == [1, None, 3]
        del f, t
        gc.collect()
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_frame_str64_null_pickle_round_trip(r_mizu):
    # an R character column arrives as the STR64 block: its null rides
    # the pickle form's payload list as None
    import pickle

    src = r"""
mizu::mizu_send(ch, data.frame(s = c("a", NA, paste0("s", 3:40000))))
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(30)
        g = pickle.loads(pickle.dumps(f))
        assert g.to_dict()["s"][:3] == ["a", None, "s3"]
        ch.send(b"")
    finally:
        ch.close()


def test_r_peer_frame_numeric_pickle_round_trip(r_mizu):
    # region-backed logical, complex and raw columns, which no Python
    # producer makes: their NA lanes pickle as the sentinels
    import pickle
    import struct

    src = r"""
n <- 40000L
df <- data.frame(
  b = rep(c(TRUE, NA, FALSE, TRUE), n / 4),
  i = rep(c(1L, NA, 3L, 4L), n / 4),
  x = rep(c(1.5, NA, NaN, 4), n / 4),
  z = rep(c(1+2i, NA, 0-1.5i, 2i), n / 4)
)
df$r <- as.raw(rep(c(0, 1, 254, 255), n / 4))
mizu::mizu_send(ch, df)
mizu::mizu_recv(ch, timeout = 60)
"""
    na32 = struct.pack("<i", -(2**31))
    na_real = struct.pack("<Q", 0x7FF00000000007A2)
    nan = struct.pack("<Q", 0x7FF8000000000000)
    want = {
        "b": struct.pack("<i", 1) + na32 + struct.pack("<2i", 0, 1),
        "i": struct.pack("<i", 1) + na32 + struct.pack("<2i", 3, 4),
        "x": struct.pack("<d", 1.5) + na_real + nan + struct.pack("<d", 4),
        "z": struct.pack("<2d", 1, 2)
        + na_real * 2
        + struct.pack("<4d", 0, -1.5, 0, 2),
        "r": bytes([0, 1, 254, 255]),
    }
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(30)
        assert _pymizu._frame_debug(f)["region"] is not None
        g = pickle.loads(pickle.dumps(f, protocol=4))
        ch.send(b"")
    finally:
        ch.close()
    assert _pymizu._frame_debug(g)["region"] is None
    names, columns, rn = g.__reduce__()[1]
    assert names == list(want) and rn is None
    assert [kind for kind, _ in columns] == ["b", "i", "g", "Z", "C"]
    for name, (_, lanes) in zip(names, columns, strict=True):
        assert lanes == want[name] * 10000, name


def test_r_peer_frame_remote_columns(r_mizu):
    # R's frame writer emits a view column as a remote leaf (tag 33):
    # the read borrows a view over the referenced region — REFHELD, one
    # counted add — and an unlinked name degrades the column to the
    # copy forms off the frame's own holds
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_FRAME_REMOTE_COLUMNS, launcher=r_mizu)
    raw = bytes(range(250)) * (REMOTE_FRAME_N // 250)
    cplx = np.arange(REMOTE_FRAME_N, dtype=np.complex128) + 2j
    assert len(raw) == REMOTE_FRAME_N
    try:
        assert ch.send(raw) is None
        assert ch.send(cplx) is None
        f = ch.recv(60)
        d = f.to_dict()
        assert type(d["r"].base).__name__ == "_ShmView"
        assert type(d["z"].base).__name__ == "_ShmView"
        assert d["r"].base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD
        assert bytes(d["r"])[:4] == raw[:4]
        assert np.array_equal(np.asarray(d["z"])[:3], cplx[:3])
        rc = d["r"].base.refcount
        ch.send(b"")
    finally:
        ch.close()
    ch.destroy()  # the names unlink: the copy forms off the holds
    d2 = f.to_dict()
    assert getattr(d2["r"], "base", None) is None
    assert getattr(d2["z"], "base", None) is None
    assert bytes(d2["r"])[:4] == raw[:4]
    assert np.array_equal(np.asarray(d2["z"])[:3], cplx[:3])
    # the producer loan released, on R's exit cadence
    assert _settled_refcount(d["r"].base, target=rc - 1) == rc - 1


R_FRAME_REMOTE_STR_COLUMN = r"""
x <- rep(c("alpha", NA_character_, "beta"), length.out = 300000L)
mizu::mizu_send(ch, x)
v <- mizu::mizu_recv(ch, timeout = 60)
df <- data.frame(a = seq_along(v), s = seq_along(v))
df[["s"]] <- v
mizu::mizu_send(ch, df)
mizu::mizu_send(ch, c(.Call(mizu:::mizu_zc_view_check, v), identical(v, x)))
"""


def test_r_peer_frame_remote_mizs_root(r_mizu):
    # a received top-level string view re-used as a frame column resolves
    # through the remote leaf's bare-name MIZS root arm
    pa = pytest.importorskip("pyarrow")
    ch = pymizu.Channel.create(R_FRAME_REMOTE_STR_COLUMN, launcher=r_mizu)
    try:
        x = ch.recv(60)
        assert type(x).__name__ == "_ShmStrView"
        assert ch.send(x) is None
        f = ch.recv(60)
        want = ["alpha", None, "beta"] * 100000
        assert f.to_dict()["s"] == want
        t = pa.table(f)
        col = t.column("s")
        assert col.type == pa.large_string()
        assert col.null_count == 100000
        assert col.slice(0, 6).to_pylist() == want[:6]
        assert ch.recv(60).tolist() == [1, 1]
    finally:
        ch.close()


R_STRVIEW_DEATH = r"""
mizu::mizu_send(ch, rep(c("x", "y"), 50000))
mizu::mizu_recv(ch, timeout = 30)
"""


@pytest.mark.skipif(
    os.name == "nt",
    reason="no unlink on Windows: the name resolves while a handle lives",
)
def test_r_peer_strview_export_after_producer_death(r_mizu):
    # the string view's Arrow export opens its own fresh mapping: once a
    # dead producer's verdict unlinked the name it fails cleanly — the
    # view itself still readable off its surviving mapping
    ch = pymizu.Channel.create(R_STRVIEW_DEATH, launcher=r_mizu)
    sview = ch.recv(30)
    kill_and_reap(ch)
    assert sview.to_list()[3] == "y"
    with pytest.raises(pymizu.MizuError):
        sview.__arrow_c_array__()


def test_py_peer_int_sentinels_stay_exact():
    # the copied-read scans are gated on a foreign writer: a
    # Python<->Python int32 holding a genuine -2^31 (or int64 a -2^63)
    # round-trips unchanged, dtype and value, no warning
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create("import pymizu\n" + PY_ECHO)
    try:
        a = np.array([1, -(2**31), 3], dtype=np.int32)
        assert ch.send(a) is None
        got = ch.recv(30)
        assert got.dtype == np.int32 and list(got) == [1, -(2**31), 3]
        b = np.array([1, -(2**63)], dtype=np.int64)
        assert ch.send(b) is None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = ch.recv(30)
        assert got.dtype == np.int64 and list(got) == [1, -(2**63)]
    finally:
        ch.close()


def test_r_peer_zero_copy_view(r_mizu):
    np = pytest.importorskip("numpy")
    src = """
x <- as.numeric(seq_len(2000000)) + 0   # materialize: an ALTREP sequence
i <- seq_len(2000000) + 0L              # would serialize, never SHM_VEC
mizu::mizu_send(ch, x)
mizu::mizu_send(ch, i)
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        v = ch.recv(30)
        assert isinstance(v, np.ndarray)
        assert v.dtype == np.dtype("float64")
        assert len(v) == 2000000
        assert v[0] == 1.0 and v[-1] == 2000000.0
        assert not v.flags.writeable
        assert type(v.base).__name__ == "_ShmView"
        with pytest.raises(ValueError):
            v[0] = 0.0
        i = ch.recv(30)
        assert i.dtype == np.dtype("int32")
        assert i[0] == 1 and i[-1] == 2000000
    finally:
        ch.close()
    # the view outlives its read (and the channel): the owner pins the
    # mapping, and a slice keeps the owner alive through its base chain
    s = v[::2]
    del v
    assert s[0] == 1.0 and s[-1] == 1999999.0


def test_r_peer_int64_roundtrip(r_mizu):
    """int64 is a native wire type: numpy int64 crosses bit-identically,
    landing in R as an integer64 vector (bit64's layout) — no conversion."""
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        for x in [
            np.array([0, 1, -1, 2**53 + 1, -(2**53) - 1], dtype=np.int64),
            np.arange(2000000, dtype=np.int64) * 2**32,  # 16 MB: SHM_VEC
        ]:
            assert ch.send(x) is None
            got = ch.recv(30)
            assert isinstance(got, np.ndarray)
            assert got.dtype == np.int64
            assert np.array_equal(got, x)
    finally:
        ch.close()


def test_r_peer_int64_na_sentinel(r_mizu):
    """INT64_MIN is NA_integer64_ (the documented sentinel) both ways. The
    R side asserts the wire bits, so the check needs no bit64 install; when
    bit64 is loadable it also confirms the is.na() semantics."""
    np = pytest.importorskip("numpy")
    src = r"""
i64le <- function(v) writeBin(unclass(v), raw(), size = 8L, endian = "little")
fromle <- function(r) readBin(r, "double", size = 8L, endian = "little",
                              n = length(r) %/% 8L)
x <- mizu::mizu_recv(ch, timeout = 30)
ok <- inherits(x, "integer64") && length(x) == 2L &&
  identical(i64le(x), as.raw(c(0, 0, 0, 0, 0, 0, 0, 0x80,
                              7, 0, 0, 0, 0, 0, 0, 0)))
if (requireNamespace("bit64", quietly = TRUE)) {
  ok <- ok && is.na(x[1L]) && !is.na(x[2L])
}
# R -> Python: an NA_integer64_ (INT64_MIN bits) and a value past 2^53
v <- structure(fromle(as.raw(c(0, 0, 0, 0, 0, 0, 0, 0x80,
                               1, 0, 0, 0, 0, 0, 0x20, 0))),
               class = "integer64")
mizu::mizu_send(ch, if (isTRUE(ok)) v else "R check failed")
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        assert ch.send(np.array([-(2**63), 7], dtype=np.int64)) is None
        with pytest.warns(UserWarning, match="to_arrow"):
            got = ch.recv(30)  # the warn-only rule: dtype unchanged
        assert isinstance(got, np.ndarray) and got.dtype == np.int64
        assert list(got) == [-(2**63), 2**53 + 1]
    finally:
        ch.close()


def test_r_peer_string_and_na(r_mizu):
    src = """
mizu::mizu_send(ch, "hello world")
mizu::mizu_send(ch, NA_character_)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        assert ch.recv(30) == "hello world"
        assert ch.recv(30) is None
    finally:
        ch.close()


def test_r_peer_set_declined_at_send(r_mizu):
    # a set has no portable home: the interchange walk raises DeclinedError
    # at send time (the peer is never sent a stream it cannot read)
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        with pytest.raises(pymizu.DeclinedError, match="set"):
            ch.send({1, 2, 3})
        # the channel is unharmed: a portable value still crosses
        assert ch.send("after") is None
        assert ch.recv(30) == "after"
    finally:
        ch.close()


def test_r_peer_masked_array_declined(r_mizu):
    """A MaskedArray is a buffer subclass (the raw tier would drop the
    mask): DeclinedError at send on a foreign channel, and the channel is
    unharmed for a portable value after it."""
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        m = np.ma.MaskedArray([1.0, 2.0], mask=[True, False])
        with pytest.raises(pymizu.DeclinedError, match="buffer subclass"):
            ch.send(m)
        a = np.array([1.5, 2.5])
        assert ch.send(a) is None
        assert np.array_equal(np.asarray(ch.recv(30)), a)
    finally:
        ch.close()


def test_r_peer_environment_declined_on_r_side(r_mizu):
    """An environment has no portable home either: the R interchange
    writer raises at send (mizu_error_not_portable), and the R side
    reports it — the private R serialize stream never crosses."""
    src = """
e <- tryCatch(mizu::mizu_send(ch, new.env()),
              error = function(e) conditionMessage(e))
mizu::mizu_send(ch, e)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        got = ch.recv(30)
        assert "not portable" in got and "environment" in got
    finally:
        ch.close()


def test_r_peer_batch_of_interop_lists(r_mizu):
    """A send_batch of R lists: every element crosses as an 'I' stream,
    in order — the foreign-payload decline of the private-codec era is
    gone from the interchange path."""
    src = """
mizu::mizu_send_batch(ch, list("a", list(1, 2)))
mizu::mizu_send(ch, "after")
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        # recv_batch drains what has arrived; the peer's two statements
        # need not land before the first drain, so accumulate
        got = []
        while len(got) < 3:
            batch = ch.recv_batch(4, timeout=30)
            if not isinstance(batch, list):
                break
            got.extend(batch)
        assert got == ["a", [1.0, 2.0], "after"]
    finally:
        ch.close()


def test_r_host_python_peer(r_mizu):
    """The other direction: an R host, a Python peer spawned through
    python -m pymizu.child, assertions on the R side."""
    script = pathlib.Path(__file__).parent / "r_host_roundtrip.R"
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_PY + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [RSCRIPT, str(script), sys.executable],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# The acceptance rows: a both-directions row per tag family, the documented
# relay shifts, the negative rows, and the identity exchange (spec-table
# coverage itself lives in the golden corpus, driven per binding).
# ---------------------------------------------------------------------------

# The Python echo peer is this test file's host program; R_ECHO is the R
# peer's loop. For R->Python->R the R program holds the value and reports
# the verdict of its own comparison.


def test_identity_exchange_reports_foreign(r_mizu):
    # an R peer reports MIZU_LANG_R with the layout caps mizu declares;
    # the word is read off the region, no launcher attribute
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        lang, caps = ch._h._peer_ident()
        assert lang == _pymizu.MIZU_LANG_R
        assert caps == _pymizu.MIZU_PY_CAPS & ~_pymizu.MIZU_CAP_MIZL_TSN
    finally:
        ch.close()


def test_py_r_py_exact_families(r_mizu):
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        exact = [
            None,
            True,
            False,
            1,
            -1,
            1.5,
            -2.5,
            1 + 2j,
            "héllo ✓",
            "",
            0,
            2147483647,
            -2147483647,
            [1, "a", [True, 2.5]],
            {"a": 1, "b": {"z": None}},
            np.array([1.5, 2.5]),
            np.array([1, 2, 3], dtype=np.int32),
            np.array([1, 2], dtype=np.int64),
            np.array([1, 255], dtype=np.uint8),
            np.array([1 + 2j, -3 + 0.5j]),
            np.array([[1.0, 2.0], [3.0, 4.0]]),  # C-order 2x2
            np.asfortranarray(np.arange(6).reshape(2, 3)),
            np.array([19000, 19001], dtype="datetime64[D]"),
            np.array(
                [1700000000000000, 1700000000500000], dtype="datetime64[us]"
            ),
        ]
        for x in exact:
            assert ch.send(x) is None
            got = ch.recv(30)
            if isinstance(x, np.ndarray):
                if x.dtype.kind == "M":
                    assert np.array_equal(got.view(np.int64), x.view(np.int64))
                else:
                    assert np.array_equal(got, x)
            else:
                assert got == x
        assert (
            ch.send(
                {"m": np.float64(1.5), "i": np.int64(7), "b": np.bool_(True)}
            )
            is None
        )
        assert ch.recv(30) == {"m": 1.5, "i": 7, "b": True}
        assert ch.send({"b": np.array([True, False])}) is None
        got = ch.recv(30)
        assert got["b"].dtype == np.bool_ and list(got["b"]) == [True, False]
    finally:
        ch.close()


def test_py_r_py_documented_shifts(r_mizu):
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        assert ch.send((1, "a")) is None
        assert ch.recv(30) == [1, "a"]
        m = np.arange(6, dtype=np.float64).reshape(2, 3)
        assert ch.send(m) is None
        got = ch.recv(30)
        assert got.flags.f_contiguous and np.array_equal(got, m)
        # stdlib date / datetime scalars return as length-1 arrays
        import datetime

        assert ch.send(datetime.date(2022, 3, 21)) is None
        got = ch.recv(30)
        assert got == np.array(["2022-03-21"], dtype="datetime64[D]")[0]
        assert ch.send(np.array([90, -3600, "NaT"], dtype="m8[s]")) is None
        got = ch.recv(30)
        assert got.dtype == np.dtype("m8[us]")
        assert got[0] == np.timedelta64(90, "s")
        assert got[1] == np.timedelta64(-1, "h")
        assert np.isnat(got[2])
        # numpy temporal scalars cross as values (not their byte view)
        assert ch.send(np.timedelta64(250, "ms")) is None
        got = ch.recv(30)
        assert got == np.array([250], dtype="m8[ms]")[0]
        assert ch.send(np.datetime64("2026-01-15")) is None
        got = ch.recv(30)
        assert got == np.array(["2026-01-15"], dtype="datetime64[D]")[0]
        assert (
            ch.send(datetime.timedelta(days=1, seconds=30, microseconds=500))
            is None
        )
        got = ch.recv(30)
        assert got == np.timedelta64(86430000500, "us")
        for a, want in [
            (np.array([5], dtype=np.int32), 5),
            (np.array([1.5]), 1.5),
            (np.array([1 + 2j]), 1 + 2j),
            (np.array([True]), True),
        ]:
            assert ch.send(a) is None
            assert ch.recv(30) == want
        # an int outside (INT_MIN, INT_MAX] -> a length-1 int64 array
        for v in [-2147483648, 2147483648, 2**53]:
            assert ch.send(v) is None
            got = ch.recv(30)
            assert got.dtype == np.int64 and got[0] == v
        # an int of exactly -2^63 -> None (the sentinel collision)
        assert ch.send(-(2**63)) is None
        assert ch.recv(30) is None
        # an int32 array holding -2^31: R reads NA_integer_ (the value
        # shift); the return hop applies the copied-read rule —
        # a foreign INT with NAs reads float64 with NA_real_-payload NaNs
        a = np.array([1, -2147483648, 3], dtype=np.int32)
        assert ch.send(a) is None
        got = ch.recv(30)
        assert got.dtype == np.float64
        assert got[0] == 1 and np.isnan(got[1]) and got[2] == 3
        assert ch.send(b"\x00\x01") is None
        assert np.array_equal(ch.recv(30), [0, 1])
        cases = [
            (np.array([1, 2], dtype=np.int8), np.int32),
            (np.array([1, 2], dtype=np.uint32), np.float64),
            (np.array([1, 2, 3], dtype=np.float32), np.float64),
            (np.array([1 + 2j, 3 + 4j], dtype=np.complex64), np.complex128),
        ]
        for a, dt in cases:
            assert ch.send(a) is None
            got = ch.recv(30)
            assert got.dtype == dt and np.allclose(got, a)
    finally:
        ch.close()


def test_r_py_r_exact_families(r_mizu):
    src = r"""
report <- function(x, expect = x) {
  mizu::mizu_send(ch, x)
  y <- mizu::mizu_recv(ch, timeout = 30)
  mizu::mizu_send(ch, identical(y, expect))
}
report(NULL)
report(TRUE)
report(1L)
report(1.5)
report(1+2i)
report("héllo ✓")
report(as.raw(c(0x00, 0xff)))
report(list(1L, "a", list(TRUE, 2.5)))
report(list(a = 1L, b = list(z = NULL)))
report(c(1.5, 2.5))
report(c(1L, 2L, 3L))
report(c(TRUE, FALSE, TRUE))   # NA-free logical stays exact (3.2)
report(c(1+2i, -3+0.5i))
report(matrix(1:6, 2, 3))
report(matrix(c(1+1i, 2+2i, 3+3i, 4+4i), 2))
report(matrix(as.raw(1:6), 2, 3))
report(list(b = c(TRUE, FALSE)))
report(as.Date("2022-03-21") + 0:2)
report(.POSIXct(c(1700000000, 1700000000.5), tz = "UTC"))
report(as.difftime(c(1.5, 2), units = "secs"))
report(as.difftime(c(1, NA), units = "secs"))
if (requireNamespace("bit64", quietly = TRUE)) {
  report(bit64::as.integer64(c(1, -1, 2^53 + 1)))
  report(bit64::as.integer64(5))          # length 1 stays integer64
  im4 <- bit64::as.integer64(1:4)
dim(im4) <- c(2L, 2L)
report(im4)
}
lx <- iconv(c("héllo", "wörld"), from = "UTF-8", to = "latin1")
mizu::mizu_send(ch, lx)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, lx))   # the strv round-trips a strv
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        n_reports = src.count("report(")
        for _ in range(n_reports):
            x = ch.recv(30)
            assert ch.send(x) is None
            verdict = ch.recv(30)
            assert verdict is True
        lx = ch.recv(30)
        assert lx == ["héllo", "wörld"]
        assert ch.send(lx) is None
        assert ch.recv(30) is True
    finally:
        ch.close()


def test_r_py_r_documented_shifts(r_mizu):
    src = r"""
report2 <- function(x, expect) {
  mizu::mizu_send(ch, x)
  y <- mizu::mizu_recv(ch, timeout = 30)
  mizu::mizu_send(ch, identical(y, expect))
}
report2(c("a", "bc"), c("a", "bc"))           # a strv round-trips a strv
report2(factor(c("b", "a"), levels = c("a", "b")),
        factor(c("b", "a"), levels = c("a", "b")))  # a factor stays a factor
report2(NA, NULL)                              # the NA scalars -> NULL
report2(NA_integer_, NULL)
report2(NA_character_, NULL)
report2(array(1:2, 2), 1:2)                    # a length-1 dim: plain vector
report2(.POSIXct(1700000000, tz = ""),
        .POSIXct(1700000000, tz = "UTC"))      # absent == "" -> "UTC"
report2(.POSIXct(1700000000, tz = "Europe/Paris"),
        .POSIXct(1700000000, tz = "UTC"))      # a named zone normalizes
report2(c(TRUE, NA), c(1L, NA))                # logical with NA -> integer
report2(as.difftime(c(1.5, 2.25), units = "mins"),
        as.difftime(c(90, 135), units = "secs"))  # units normalize to secs
# integer with NA: 3.2's copied-read rule reads the foreign INT as
# float64 with NA_real_-payload NaNs — the relay returns numeric (3.2)
report2(c(1L, NA, -3L), c(1, NA, -3))
report2(c(1L, NA), c(1, NA))
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        n_reports = src.count("report2(")
        for _ in range(n_reports):
            x = ch.recv(30)
            assert ch.send(x) is None
            verdict = ch.recv(30)
            assert verdict is True
    finally:
        ch.close()


def test_r_region_readers(r_mizu):
    np = pytest.importorskip("numpy")
    # the region-tier readers (and two copy-tier dim arms): R sends, Python
    # asserts the home or the read error and acks, R stopifnot()s the ack
    src = r"""
report <- function(x) {
  mizu::mizu_send(ch, x)
  stopifnot(isTRUE(mizu::mizu_recv(ch, timeout = 60)))
}
report(matrix(c(TRUE, NA), 2))
report(matrix(c(1L, NA), 2))
report(structure(runif(40000) * 1e9, class = c("POSIXct", "POSIXt")))
report(structure(runif(40000) * 100, class = "difftime", units = "hours"))
report(array(runif(40000), dim = c(40000L, rep(1L, 39L))))
report(data.frame(z = complex(40000)))
report(structure(as.list(runif(40000)), names = paste0("k", 1:40000),
                 class = "foo"))
report(data.frame(t = structure(rep(1e13, 40000),
                                class = c("POSIXct", "POSIXt"))))
report(data.frame(u = structure(rep(1e13, 40000), class = "difftime",
                                units = "secs")))
report(data.frame(d = structure(rep(3e9, 40000), class = "Date")))
report(data.frame(x = 1:40000, l = I(as.list(1:40000))))
report(structure(1e13, class = "difftime", units = "secs"))
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)

    def check_complex(col):
        assert col.dtype == np.complex128

    try:
        m = ch.recv(60)  # a logical matrix with NA: int32, the sentinel
        assert m.dtype == np.int32 and m.shape == (2, 1)
        assert m[0, 0] == 1 and m[1, 0] == -(2**31)
        ch.send(True)
        m = ch.recv(60)  # an integer matrix with NA: float64, NA_real_
        assert m.dtype == np.float64 and m.shape == (2, 1)
        assert m[0, 0] == 1 and np.isnan(m[1, 0])
        ch.send(True)
        m = ch.recv(60)  # a region POSIXct leaf
        assert m.dtype == np.dtype("datetime64[us]") and m.shape == (40000,)
        ch.send(True)
        m = ch.recv(60)  # a region difftime leaf, hours to µs
        assert m.dtype == np.dtype("timedelta64[us]") and m.shape == (40000,)
        ch.send(True)
        with pytest.raises(pymizu.MizuError, match="a dim past 32 axes"):
            ch.recv(60)
        ch.send(True)
        # the complex column of a region frame
        export_then_ack(
            ch,
            ch.recv(60),
            lambda frame: frame.to_dict()["z"],
            check_complex,
            ack=True,
        )
        # the read errors (each payload consumed, the channel unharmed)
        for msg in ["attributed list", "POSIXct value", "difftime value"]:
            with pytest.raises(pymizu.MizuError, match=msg):
                ch.recv(60)
            ch.send(True)

        def check_date64(col):
            assert col.dtype == np.dtype("datetime64[D]")
            assert col.view(np.int64).tolist() == [3_000_000_000] * 40000

        export_then_ack(
            ch,
            ch.recv(60),
            lambda frame: frame.to_dict()["d"],
            check_date64,
            ack=True,
        )
        for msg in ["frame column of this form", "difftime value"]:
            with pytest.raises(pymizu.MizuError, match=msg):
                ch.recv(60)
            ch.send(True)
    finally:
        ch.close()


def test_crosslang_negative_rows(r_mizu):
    np = pytest.importorskip("numpy")
    # R-side send-time declines (mizu_error_not_portable), reported back
    src = r"""
report_err <- function(x) {
  e <- tryCatch({ mizu::mizu_send(ch, x); "no error" },
                error = function(e) conditionMessage(e))
  mizu::mizu_send(ch, e)
}
mizu::mizu_send(ch, ordered(c("a", "b")))
df <- data.frame(x = 1:2)
class(df) <- c("tbl_df", "tbl", "data.frame") # a tibble's shape, no package
mizu::mizu_send(ch, df)   # a tibble crosses now (MIZU_CAP_LABELED)
bs <- "héllo"
Encoding(bs) <- "bytes"
report_err(bs)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        got = ch.recv(30)
        assert got == pymizu.Factor(["a", "b"], ordered=True)
        f = ch.recv(30)  # the tibble: the full class vector rides the stash
        assert isinstance(f, pymizu.Frame)
        assert f._r_attrs[0] == ("tbl_df", "tbl", "data.frame")
        got = ch.recv(30)
        assert "not portable" in got
    finally:
        ch.close()
    # Python-side DeclinedErrors over the live foreign channel
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        with pytest.raises(pymizu.DeclinedError, match="calendar"):
            ch.send(np.array([1], dtype="m8[M]"))
        with pytest.raises(pymizu.DeclinedError, match="nanosecond"):
            ch.send(np.array([1], dtype="m8[ps]"))
        pa = pytest.importorskip("pyarrow")
        with pytest.raises(pymizu.DeclinedError, match="no portable home"):
            ch.send(pa.table({"t": pa.array([1], type=pa.time32("s"))}))
        pl = pytest.importorskip("polars")
        # a polars Enum (exports ordered) crosses as an ordered factor
        ch.send(pl.Series("e", ["a"], dtype=pl.Enum(["a", "b"])))
        assert ch.recv(30) == pymizu.Factor(
            ["a"], levels=["a", "b"], ordered=True
        )
        ch.send(
            pa.table(
                {
                    "c": pa.DictionaryArray.from_arrays(
                        [0], pa.array(["a"]), ordered=True
                    )
                }
            )
        )
        got = ch.recv(30)
        assert pa.table(got).schema.field("c").type.ordered
        pd = pytest.importorskip("pandas")
        with pytest.raises(pymizu.DeclinedError):
            ch.send(
                pd.DataFrame(
                    {
                        "o": pd.Series(
                            [1, "x"], dtype=object
                        )  # pyarrow rejects
                    }
                )
            )
    finally:
        ch.close()


def test_crosslang_frame_and_arrow_consumers(r_mizu):
    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    src = r"""
df <- data.frame(
  n = c(1.5, 2.5, 3.5),
  f = factor(c("a", "b", "a")),
  s = c("x", "y", "z"),
  i = 1:3
)
mizu::mizu_send(ch, df)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(30)
        assert isinstance(f, pymizu.Frame)
        d = f.to_dict()
        assert d["n"].tolist() == [1.5, 2.5, 3.5]
        assert d["f"] == ["a", "b", "a"]
        assert d["s"] == ["x", "y", "z"]
        assert d["i"].tolist() == [1, 2, 3]
        assert f.row_names is None
        assert pl.DataFrame(f).to_dicts() == [
            {"n": 1.5, "f": "a", "s": "x", "i": 1},
            {"n": 2.5, "f": "b", "s": "y", "i": 2},
            {"n": 3.5, "f": "a", "s": "z", "i": 3},
        ]
        t = pa.table(f)
        assert t.num_rows == 3
        assert t.to_pydict() == {
            "n": [1.5, 2.5, 3.5],
            "f": ["a", "b", "a"],
            "s": ["x", "y", "z"],
            "i": [1, 2, 3],
        }
        assert str(pa.table(f).schema.field("f").type).startswith("dictionary")
    finally:
        ch.close()


def test_crosslang_frame_relay_through_export(r_mizu):
    # a data.frame relayed R -> Python -> R through the received Frame's
    # own export: factor columns, row names and extended attributes included
    src = r"""
relay <- function(df) {
  mizu::mizu_send(ch, df)
  f <- mizu::mizu_recv(ch, timeout = 30)
  mizu::mizu_send(ch, f)
  y <- mizu::mizu_recv(ch, timeout = 30)
  mizu::mizu_send(ch, identical(y, df))
}
relay(data.frame(n = c(1.5, 2.5), f = factor(c("a", "b"))))
relay(data.frame(x = 1:3, row.names = c("a", "b", "c")))
relay(data.frame(x = 1:3, row.names = c(10L, 20L, 30L)))
extended <- data.frame(x = 1:3, row.names = c("a", "b", "c"))
class(extended) <- c("tbl_df", "tbl", "data.frame")
attr(extended, "note") <- "hello"
relay(extended)
relay(data.frame(d = as.Date("2020-01-01") + 0:2,
                 t = .POSIXct(c(1700000000, 1700000001, 1700000002),
                              tz = "UTC")))
relay(data.frame(u = as.difftime(c(90, 135, NA), units = "secs"),
                 x = 1:3))
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        for _ in range(src.count("relay(")):
            f = ch.recv(30)
            assert isinstance(f, pymizu.Frame)
            assert ch.send(f) is None
            f2 = ch.recv(30)  # R echoes the data.frame back
            assert ch.send(f2) is None
            assert ch.recv(30) is True
    finally:
        ch.close()


def test_crosslang_frame_stash_mizl_roundtrip(r_mizu):
    # the _r_attrs stash splices verbatim through the same-language MIZL
    # tier: the full class vector, the extra attrs, the automatic row
    # names — and the values
    np = pytest.importorskip("numpy")
    src = r"""
df <- data.frame(n = as.numeric(seq_len(20000)), i = seq_len(20000))
class(df) <- c("tbl_df", "tbl", "data.frame")
attr(df, "note") <- "hello"
mizu::mizu_send(ch, df)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(30)
        assert isinstance(f, pymizu.Frame)
        assert f._r_attrs[0] == ("tbl_df", "tbl", "data.frame")
        assert len(f._r_attrs[1]) == 1  # the "note" extra
        assert f.row_names is None
    finally:
        ch.close()
    echo = pymizu.Channel.create("import pymizu\n" + PY_ECHO)
    try:
        assert echo.send(f) is None  # past the floor: one MIZL region
        got = echo.recv(30)
        assert isinstance(got, pymizu.Frame)
        assert got._r_attrs == f._r_attrs
        d = got.to_dict()
        assert np.array_equal(np.asarray(d["n"]), np.arange(1, 20001) + 0.0)
        assert np.array_equal(np.asarray(d["i"]), np.arange(1, 20001))
    finally:
        echo.close()


def test_crosslang_arrow_frames_to_dataframe(r_mizu):
    src = r"""
chk <- function(expected_names, n) {
  df <- mizu::mizu_recv(ch, timeout = 30)
  mizu::mizu_send(ch, is.data.frame(df) &&
    identical(names(df), expected_names) && nrow(df) == n)
}
chk(c("s", "x", "c"), 3L)
chk(c("a", "b"), 4L)
chk(c("s", "o", "i", "c"), 2L)
df <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, inherits(df$u, "difftime") &&
  identical(as.double(df$u), c(90, NA, 86400)))
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        pl = pytest.importorskip("polars")
        ch.send(
            pl.DataFrame(
                {
                    "s": ["a", "b", None],
                    "x": [1, 2, 3],
                    "c": pl.Series(["u", "v", "u"], dtype=pl.Categorical),
                }
            )
        )
        assert ch.recv(30) is True
        pa = pytest.importorskip("pyarrow")
        ch.send(
            pa.table(
                {
                    "a": pa.chunked_array([[1, 2], [3, 4]]),
                    "b": pa.chunked_array([["x", "y"], ["z", "w"]]),
                }
            )
        )
        assert ch.recv(30) is True
        pd = pytest.importorskip("pandas")
        ch.send(
            pd.DataFrame(
                {
                    "s": pd.array(["a", "b"], dtype="str"),
                    "o": pd.Series(["x", None], dtype=object),
                    "i": pd.array([1, None], dtype="Int64"),
                    "c": pd.Series(
                        ["u", "v"], dtype=pd.CategoricalDtype(["u", "v"])
                    ),
                }
            )
        )
        assert ch.recv(30) is True
        # an Arrow duration column: the R home is a difftime in seconds
        ch.send(
            pa.table(
                {
                    "u": pa.array([90, None, 86400], type=pa.duration("s")),
                }
            )
        )
        assert ch.recv(30) is True
    finally:
        ch.close()


def test_crosslang_real_relay_via_arrow_exact(r_mizu):
    # R->Py->R through the view's Arrow export: NA_real_ crosses as an
    # Arrow null (back to NA), a genuine NaN stays a value
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    src = r"""
x <- as.numeric(seq_len(100000)) + 0
x[2] <- NA_real_
x[3] <- NaN
mizu::mizu_send(ch, x)
df <- mizu::mizu_recv(ch, timeout = 60)
ok <- tryCatch({
  stopifnot(is.data.frame(df), is.double(df$x),
            identical(length(df$x), length(x)),
            is.na(df$x[2]) && !is.nan(df$x[2]),
            is.nan(df$x[3]),
            identical(df$x[-(2:3)], x[-(2:3)]))
  TRUE
}, error = function(e) conditionMessage(e))
mizu::mizu_send(ch, if (isTRUE(ok)) "OK" else ok)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        view = _exporter(np.asarray(ch.recv(timeout=60)))
        assert view is not None
        arr = pa.array(view)
        assert arr.null_count == 1
        assert ch.send(pa.table({"x": arr})) is None
        assert ch.recv(timeout=60) == "OK"
    finally:
        ch.close()


def test_crosslang_uint64_frame_exact_to_py(r_arrow):
    # R's uint64 Arrow column lands verbatim (both bindings advertise
    # MIZU_CAP_MIZL_U64V): dtype, the past-2^63 lanes and the nulls exact
    pa = pytest.importorskip("pyarrow")
    src = r"""
i <- arrow::Array$create(
  c(0, -9.2233720368547758e18, NA, 9007199254740994, rep(1, 9996)))
u <- i$cast(arrow::int64(), safe = FALSE)$cast(arrow::uint64(), safe = FALSE)
mizu::mizu_send(ch, arrow::arrow_table(u = u))
mizu::mizu_recv(ch, timeout = 30)
"""
    ch = pymizu.Channel.create(src, launcher=r_arrow)
    try:
        f = ch.recv(timeout=60)
        out = pa.table(f)
        assert out.schema.field("u").type == pa.uint64()
        assert out.column("u").to_pylist()[:6] == [
            0,
            2**63,
            None,
            2**53 + 2,
            1,
            1,
        ]
        ch.send("ack")
    finally:
        ch.close()


def test_crosslang_uint64_frame_exact_to_r(r_arrow):
    # Py->R is verbatim too (the verdict keys on the reader's caps, which
    # mizu advertises): R's Arrow export of the landing is bit-exact; the
    # value landing stays double + NA past 2^53, warned at the read
    pa = pytest.importorskip("pyarrow")
    src = r"""
df <- mizu::mizu_recv(ch, timeout = 60)
warned <- tryCatch({ df$u + 0; FALSE }, warning = function(w) TRUE)
v <- suppressWarnings(df$u + 0)
s <- mizu::mizu_as_arrow(df)
fmt <- s$get_schema()$children$u$format
tab <- arrow::as_arrow_table(s)
ok <- tryCatch({
  stopifnot(fmt == "L", warned,
            is.na(v[2]) && is.na(v[3]) && is.na(v[4]) && v[1] == 0 &&
              v[5] == 1,
            identical(tab$u$cast(arrow::utf8())$as_vector()[1:5],
                      c("0", "9223372036854775808", NA, "9007199254740994",
                        "1")))
  TRUE
}, error = function(e) conditionMessage(e))
mizu::mizu_send(ch, if (isTRUE(ok)) "OK" else ok)
"""
    ch = pymizu.Channel.create(src, launcher=r_arrow)
    try:
        u = pa.array(
            [0, 2**63, None, 2**53 + 2] + [1] * 9996, type=pa.uint64()
        )
        assert ch.send(pa.table({"u": u})) is None
        assert ch.recv(timeout=60) == "OK"
    finally:
        ch.close()


def test_crosslang_arrow_ns_temporal_to_r(r_mizu):
    # a nanosecond Arrow column reaches R in the double-second POSIXct /
    # difftime form
    src = r"""
df <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, inherits(df$t, "POSIXct") &&
  identical(attr(df$t, "tzone"), "America/New_York"))
mizu::mizu_send(ch, as.numeric(df$t))
df <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, inherits(df$u, "difftime"))
mizu::mizu_send(ch, as.double(df$u))
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        np = pytest.importorskip("numpy")
        pa = pytest.importorskip("pyarrow")
        ch.send(
            pa.table(
                {
                    "t": pa.array(
                        [1700000000123456789, None, -3600000000001],
                        type=pa.timestamp("ns", tz="America/New_York"),
                    ),
                }
            )
        )
        assert ch.recv(30) is True
        got = ch.recv(30)
        assert got[0] == 1700000000123456789 * 1e-9
        assert np.isnan(got[1])
        assert got[2] == -3600000000001 * 1e-9
        ch.send(
            pa.table(
                {
                    "u": pa.array(
                        [90, None, 86400000000000], type=pa.duration("ns")
                    ),
                }
            )
        )
        assert ch.recv(30) is True
        got = ch.recv(30)
        assert got[0] == 90 * 1e-9
        assert np.isnan(got[1])
        assert got[2] == 86400000000000 * 1e-9
    finally:
        ch.close()


def test_crosslang_altrep_and_large_attributed(r_mizu):
    np = pytest.importorskip("numpy")
    # compact sequences cross value-exact, the sender staying compact;
    # a big one crosses as a zero-copy view
    src = r"""
x <- 1:100000
mizu::mizu_send(ch, x)
mizu::mizu_send(ch, length(serialize(x, NULL)) < 1000L)
big <- 1:1e7
mizu::mizu_send(ch, big)
mizu::mizu_send(ch, length(serialize(big, NULL)) < 1000L)
df <- data.frame(a = 1:100000, b = seq(0, 1, length.out = 100000))
mizu::mizu_send(ch, df)
f <- factor(rep(c("a", "b"), length.out = 100000))
mizu::mizu_send(ch, f)
e <- tryCatch({
  nv <- runif(100000)
  names(nv) <- paste0("n", seq_along(nv))
  mizu::mizu_send(ch, nv)
  "no error"
}, error = function(e) conditionMessage(e))
mizu::mizu_send(ch, e)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        got = ch.recv(30)
        assert np.array_equal(np.asarray(got), np.arange(1, 100001))
        assert ch.recv(30) is True  # the sender is still compact
        big = ch.recv(30)
        assert isinstance(big, np.ndarray) and not big.flags.writeable
        assert big[0] == 1 and big[-1] == 1e7
        assert ch.recv(30) is True
        f = ch.recv(30)
        d = f.to_dict()
        assert d["a"].tolist()[:3] == [1, 2, 3]
        assert d["b"].tolist()[-1] == 1.0
        fac = ch.recv(30)
        assert type(fac) is pymizu.Factor and fac._view is not None
        assert list(fac) == ["a", "b"] * 50000
        got = ch.recv(30)  # the named vector: the layout write + blob
        assert isinstance(got, pymizu.DimArray)
        assert got.names is not None
        assert got.names[0] == "n1" and got.names[-1] == "n100000"
    finally:
        ch.close()


def test_crosslang_labeled_extent1(r_mizu):
    pytest.importorskip("numpy")
    # extent-1 label positions: the 0x04 scalar collapse would break the
    # R -> Python hop (a bare str entry has no home, an NA one reads as
    # a nil axis) — both directions identical()
    src = r"""
t0 <- table("a")
mizu::mizu_send(ch, t0)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, t0))
e1 <- array(1, 1L, list(NA_character_))
mizu::mizu_send(ch, e1)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, e1))
n1 <- structure(1, names = NA_character_)
mizu::mizu_send(ch, n1)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, n1))
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        t0 = ch.recv(30)
        assert isinstance(t0, pymizu.DimArray)
        assert t0.dimnames == (("a",),) and t0.axis_names == ("",)
        assert t0.r_class == "table"
        assert ch.send(t0) is None
        assert ch.recv(30) is True
        e1 = ch.recv(30)
        assert e1.dimnames == ((None,),)
        assert ch.send(e1) is None
        assert ch.recv(30) is True
        n1 = ch.recv(30)
        assert n1.names == (None,)
        assert ch.send(n1) is None
        assert ch.recv(30) is True
    finally:
        ch.close()


def test_crosslang_matrices_and_mixed_dict(r_mizu):
    np = pytest.importorskip("numpy")
    src = r"""
m <- matrix(c(1.5, 2.5, 3.5, 4.5, 5.5, 6.5), 2, 3)
mizu::mizu_send(ch, m)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, m))
a <- array(1:8, c(2, 2, 2))
mizu::mizu_send(ch, a)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, a))
im <- bit64::as.integer64(1:6)
dim(im) <- c(2L, 3L)   # class preserved (base matrix() would drop it)
mizu::mizu_send(ch, im)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, im))
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        got = ch.recv(30)
        assert got.shape == (2, 3) and got.flags.f_contiguous
        assert ch.send(got) is None
        assert ch.recv(30) is True
        got = ch.recv(30)
        assert got.shape == (2, 2, 2)
        assert ch.send(got) is None
        assert ch.recv(30) is True
        got = ch.recv(30)
        assert got.dtype == np.int64 and got.shape == (2, 3)
        assert ch.send(got) is None
        assert ch.recv(30) is True
    finally:
        ch.close()
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        x = {
            "floats": np.array([1.5, 2.5]),
            "ints": np.array([1, 2], dtype=np.int32),
            "flags": np.array([True, False]),
            "strings": ["a", None, "c"],
            "count": 3,
            "label": "exp",
        }
        assert ch.send(x) is None
        got = ch.recv(30)
        assert set(got) == set(x)
        assert np.array_equal(got["floats"], x["floats"])
        assert np.array_equal(got["ints"], x["ints"])
        assert got["strings"] == ["a", None, "c"]
        assert got["flags"].dtype == np.bool_
        assert got["count"] == 3 and got["label"] == "exp"
    finally:
        ch.close()


# ---------------------------------------------------------------------------
# Attributed layouts R -> Python — the region-backed homes (the
# MIZL tree wrap, the region-backed Frame, MIZH attr roots) and the validity
# sections on foreign sends.


R_REGION_FRAME = r"""
df <- data.frame(x = 1:300000, y = runif(300000),
                 s = rep(c("a", "b", NA), 100000),
                 stringsAsFactors = FALSE)
mizu::mizu_send(ch, df)
mizu::mizu_recv(ch, timeout = 60)
"""


def test_r_peer_frame_region_backed(r_mizu):
    # an R data.frame past the zc floor crosses as one MIZL region: the
    # numeric columns are views over the shared pages, the string column
    # reads off its MIZS block; row.names automatic -> None
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_REGION_FRAME, launcher=r_mizu)
    try:
        f = ch.recv(60)
        assert type(f).__name__ == "Frame"
        assert len(f) == 300000 and f.names == ("x", "y", "s")
        assert f.row_names is None
        d = f.to_dict()
        assert d["x"].dtype == np.int32 and not d["x"].flags.writeable
        assert type(d["x"].base).__name__ == "_ShmView"
        assert d["x"][:5].tolist() == [1, 2, 3, 4, 5]
        assert d["y"].dtype == np.float64 and not d["y"].flags.writeable
        assert d["s"][:5] == ["a", "b", None, "a", "b"]
    finally:
        ch.close()


def test_r_peer_frame_factor_and_int64_columns(r_mizu):
    # a factor leaf is a dictionary column (the region's 1-based codes, the
    # blob's levels); an integer64 leaf rides directory tag 32 to int64
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    src = r"""
df <- data.frame(f = factor(rep(c("aa", "bb", NA), 100000)),
                 z = factor(rep(NA_character_, 300000),
                            levels = c("aa", "bb")),
                 i = bit64::as.integer64(1:300000))
mizu::mizu_send(ch, df)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(60)
        d = f.to_dict()
        assert d["f"][:5] == ["aa", "bb", None, "aa", "bb"]
        assert d["i"].dtype == np.int64 and d["i"][:3].tolist() == [1, 2, 3]
        g = pickle.loads(pickle.dumps(f, protocol=4))
        gd = g.to_dict()
        assert gd["f"][:5] == ["aa", "bb", None, "aa", "bb"]
        assert set(gd["z"]) == {None}
        t = pa.table(f)
        assert t.schema.field("f").type == pa.dictionary(
            pa.int32(), pa.string()
        )
        assert t.column("f").null_count == 100000
        assert t.column("f").slice(0, 3).to_pylist() == ["aa", "bb", None]
        assert t.schema.field("i").type == pa.int64()
    finally:
        ch.close()


def test_r_peer_frame_factor_code_outside_levels_rejected_pickle(r_mizu):
    src = r"""
df <- data.frame(x = 1:300000)
df$f <- structure(rep.int(2L, 300000), levels = "a", class = "factor")
mizu::mizu_send(ch, df)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(60)
        with pytest.raises(
            pymizu.MizuError, match="factor code outside the levels"
        ):
            pickle.dumps(f, protocol=4)
    finally:
        ch.close()


def test_r_peer_frame_date_posixct_columns(r_mizu):
    # Date / POSIXct columns convert (owned): date32 and timestamp[us],
    # the POSIXct tzone kept as export metadata
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    src = r"""
df <- data.frame(d = as.Date("2024-01-01") + 0:299999,
                 p = as.POSIXct("2024-01-01 00:00:00", tz = "UTC") +
                   0:299999)
mizu::mizu_send(ch, df)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(60)
        d = f.to_dict()
        assert d["d"].dtype == np.dtype("datetime64[D]")
        assert str(d["d"][1]) == "2024-01-02"
        assert d["p"].dtype == np.dtype("datetime64[us]")
        t = pa.table(f)
        assert t.schema.field("d").type == pa.date32()
        assert t.schema.field("p").type == pa.timestamp("us", tz="UTC")
        assert t.column("p").null_count == 0
    finally:
        ch.close()


def test_r_peer_frame_difftime_column(r_mizu):
    # a difftime column converts (owned): duration[us] on the export,
    # the NA an int64 NaT; units normalize to seconds
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    src = r"""
df <- data.frame(u = as.difftime(seq_len(300000) / 2, units = "mins"),
                 x = seq_len(300000) + 0)
df$u[2] <- NA
mizu::mizu_send(ch, df)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(60)
        d = f.to_dict()
        assert d["u"].dtype == np.dtype("timedelta64[us]")
        assert d["u"][0] == np.timedelta64(30, "s")
        assert np.isnat(d["u"][1])
        assert d["u"][2] == np.timedelta64(90, "s")
        t = pa.table(f)
        assert t.schema.field("u").type == pa.duration("us")
        assert t.column("u").null_count == 1
        assert t.schema.field("x").type == pa.float64()
    finally:
        ch.close()


def test_r_peer_frame_row_names(r_mizu):
    # non-automatic row.names ride the root blob: character as a list,
    # integer as an int32 array
    np = pytest.importorskip("numpy")
    src = r"""
df <- data.frame(x = 1:300000, y = runif(300000))
row.names(df) <- paste0("r", 1:300000)
mizu::mizu_send(ch, df)
df2 <- data.frame(x = 1:300000)
row.names(df2) <- as.integer(seq(2, 600000, by = 2))
mizu::mizu_send(ch, df2)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(60)
        assert f.row_names[:3] == ["r1", "r2", "r3"]
        f2 = ch.recv(60)
        assert f2.row_names.dtype == np.int32
        assert f2.row_names[:3].tolist() == [2, 4, 6]
    finally:
        ch.close()


def test_r_peer_factor_standalone_region(r_mizu):
    # a standalone factor past the floor: an MIZH INT root with the factor
    # blob, wrapped in place
    src = r"""
f <- factor(rep(c("x", "y", NA), 100000))
mizu::mizu_send(ch, f)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(60)
        assert type(f) is pymizu.Factor and len(f) == 300000
        assert f._view is not None
        assert list(f[:5]) == ["x", "y", None, "x", "y"]
    finally:
        ch.close()


def test_r_peer_matrix_region_f_order(r_mizu):
    # a matrix past the floor arrives as an F-order view over the region
    # (the {dim} blob on an MIZH root); a re-send crosses by value with
    # its shape — REF stays a 1-D rule — value-exact both ways
    np = pytest.importorskip("numpy")
    src = r"""
m <- matrix(runif(200000), nrow = 400)
mizu::mizu_send(ch, m)
y <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(y, m))
im <- bit64::as.integer64(1:200000)
dim(im) <- c(400L, 500L)
mizu::mizu_send(ch, im)
z <- mizu::mizu_recv(ch, timeout = 30)
mizu::mizu_send(ch, identical(z, im))
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        m = ch.recv(60)
        assert m.shape == (400, 500) and m.flags.f_contiguous
        assert m.dtype == np.float64 and not m.flags.writeable
        assert ch.send(m) is None  # F-order: by value
        assert ch.recv(30) is True
        im = ch.recv(60)
        assert im.shape == (400, 500) and im.flags.f_contiguous
        assert im.dtype == np.int64 and im[:3, 0].tolist() == [1, 2, 3]
        assert im[0, :3].tolist() == [1, 401, 801]  # F-order layout
        assert ch.send(np.ascontiguousarray(im)) is None
        assert ch.recv(30) is True
    finally:
        ch.close()


def test_r_peer_date_posixct_region(r_mizu):
    # Date / POSIXct MIZH roots materialize datetime64 off the shared
    # pages (one conversion copy)
    np = pytest.importorskip("numpy")
    src = r"""
d <- as.Date("2024-01-01") + 0:299999
mizu::mizu_send(ch, d)
p <- as.POSIXct("2024-01-01 00:00:00", tz = "UTC") + 0:299999
mizu::mizu_send(ch, p)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        d = ch.recv(60)
        assert d.dtype == np.dtype("datetime64[D]")
        assert str(d[0]) == "2024-01-01"
        expected = np.datetime64("2024-01-01") + np.timedelta64(299999, "D")
        assert d[-1] == expected
        p = ch.recv(60)
        assert p.dtype == np.dtype("datetime64[us]")
        assert p[0] == np.datetime64("2024-01-01T00:00:00.000000")
    finally:
        ch.close()


def test_r_peer_named_list_dict_of_views(r_mizu):
    # a large named list crosses as one region: a dict of views over the
    # shared pages (one loan), not an 'I' copy
    np = pytest.importorskip("numpy")
    src = r"""
x <- list(a = runif(200000), b = 1:200000)
mizu::mizu_send(ch, x)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        d = ch.recv(60)
        assert type(d) is dict and sorted(d) == ["a", "b"]
        assert type(d["a"].base).__name__ == "_ShmView"
        assert d["a"].dtype == np.float64 and not d["a"].flags.writeable
        assert d["b"][:3].tolist() == [1, 2, 3]
        # one loan for the whole tree: both views name one region
        assert _settled_refcount(d["a"].base) == d["b"].base.refcount == 1
    finally:
        ch.close()


def test_r_peer_nested_tree(r_mizu):
    # a nested tree recurses: dict homes within an unnamed list, string
    # leaves as string views over the same region
    np = pytest.importorskip("numpy")
    src = r"""
nested <- list(p = list(q = runif(200000)),
               r = list(s = 1:200000, t = "hi"))
mizu::mizu_send(ch, nested)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        n = ch.recv(60)
        assert type(n) is dict and sorted(n) == ["p", "r"]
        assert n["p"]["q"].dtype == np.float64
        assert n["r"]["s"][:2].tolist() == [1, 2]
        assert n["r"]["t"].to_list() == ["hi"]
        assert _settled_refcount(n["p"]["q"].base) == 1
    finally:
        ch.close()


R_PATH_REF = r"""
x <- list(runif(200000), 1:200000)
mizu::mizu_send(ch, x)
v <- mizu::mizu_recv(ch, timeout = 30)   # the REF back: R's own view
el <- v[[2]]                              # an element view (a path REF)
mizu::mizu_send(ch, el)
mizu::mizu_recv(ch, timeout = 60)
"""


def test_r_peer_path_ref(r_mizu):
    # an R element view re-sent crosses as a path REF: the tree walk
    # resolves it to the element's wrap over the same region
    pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_PATH_REF, launcher=r_mizu)
    try:
        x = ch.recv(60)
        assert ch.send(x) is None
        el = ch.recv(60)
        assert type(el).__name__ == "ndarray"
        assert el[:4].tolist() == [1, 2, 3, 4]
        assert type(el.base).__name__ == "_ShmView"
    finally:
        ch.close()


R_FRAME_REF = r"""
df <- data.frame(a = runif(200000), b = 1:200000)
mizu::mizu_send(ch, df)
v <- mizu::mizu_recv(ch, timeout = 30)   # the frame REF: R's own view
mizu::mizu_send(ch, c(identical(v, df),
                      .Call(mizu:::mizu_zc_refcount, v)[[2L]] %% 2L == 1L))
mizu::mizu_recv(ch, timeout = 60)
"""


def test_r_peer_frame_ref(r_mizu):
    # a received Frame re-sent whole crosses as a REF naming R's own
    # region (REFHELD): R's view of it is identical() to what it sent
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_FRAME_REF, launcher=r_mizu)
    try:
        f = ch.recv(60)
        assert type(f).__name__ == "Frame"
        assert ch.send(f) is None
        assert np.asarray(ch.recv(30)).tolist() == [1, 1]
    finally:
        ch.close()


R_REFCOUNT = r"""
df <- data.frame(x = 1:300000, y = runif(300000))
mizu::mizu_send(ch, df)
v <- mizu::mizu_recv(ch, timeout = 30)   # the REF back: R's own view
mizu::mizu_send(ch, .Call(mizu:::mizu_zc_refcount, v)[[1L]])
mizu::mizu_recv(ch, timeout = 30)         # Python dropped the tree
mizu::mizu_send(ch, .Call(mizu:::mizu_zc_refcount, v)[[1L]])
mizu::mizu_recv(ch, timeout = 60)
"""


def test_r_peer_tree_refcount_balance(r_mizu):
    # one counted zc-ref per tree: the wrap adds one, the last view's
    # death subs it — the region's refcount returns to the producer's
    pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_REFCOUNT, launcher=r_mizu)
    try:
        f = ch.recv(60)
        v = f.to_dict()["x"].base
        # the tree's wrap, R's producer loan reaped
        assert _settled_refcount(v) == 1
        assert ch.send(f) is None
        # R's producer loan is reaped by its own later verbs, so the
        # steady state is the tree anchor + R's own view ...
        assert ch.recv(30) == 2
        del f, v
        gc.collect()
        assert ch.send("drop") is None
        # ... then just R's view: the tree anchor's sub fired
        assert ch.recv(30) == 1
    finally:
        ch.close()


def test_r_peer_frame_export_polars(r_mizu):
    # the region-backed Frame's Arrow export: polars ingests the stream
    # zero-copy — every fixed-width column's data pointer inside the
    # acquisition's own mapping, the string column's variadic buffer too
    pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)
    src = r"""
df <- data.frame(x = c(1:299999, NA), y = runif(300000),
                 s = rep(c("short", strrep("long", 1000), NA), 100000),
                 stringsAsFactors = FALSE)
mizu::mizu_send(ch, df)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(60)
        pf = _pl_from_arrow_frame(pl, f)
        assert pf.schema == {"x": pl.Int32, "y": pl.Float64, "s": pl.String}
        assert pf["x"].null_count() == 1 and pf["s"].null_count() == 100000
        spans = pymizu._pymizu._debug_export_spans()
        ptrs = _polars_col_buffers(pf)
        # Int32 / Float64: the values buffer; String: the variadic data
        # buffer (a >12-byte string keeps it non-inline)
        for p in (ptrs[0][1], ptrs[1][1], ptrs[2][2]):
            assert any(a <= p < a + s for a, s in spans)
    finally:
        ch.close()


def test_r_peer_frame_export_survives_frame(r_mizu):
    # the export's loan is its own: a consumer holding the arrays pins
    # the region past the Frame's death. A fully conforming consumer
    # (the explicit pyarrow reader) runs the C-side release chain to
    # zero — sub and unmap; polars keeps some structs past del + gc
    # (consumer-side), so its half asserts survival, not the release
    pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)
    ch = pymizu.Channel.create(R_REGION_FRAME, launcher=r_mizu)
    try:
        f = ch.recv(60)
        before = set(pymizu._pymizu._debug_export_spans())
        reader = pa.RecordBatchStreamReader.from_stream(f)
        t = reader.read_all()
        assert t.num_rows == 300000
        assert len(set(pymizu._pymizu._debug_export_spans()) - before) == 1
        del reader, t
        gc.collect()
        assert set(pymizu._pymizu._debug_export_spans()) == before
        v = f.to_dict()["x"].base
        assert _settled_refcount(v) == 1
        pf = _pl_from_arrow_frame(pl, f)
        assert v.refcount == 2  # + the export's acquisition
        del f, v
        gc.collect()
        # polars holds the arrays: the region stays mapped, the data valid
        assert len(set(pymizu._pymizu._debug_export_spans()) - before) == 1
        assert pf["x"][0] == 1
        del pf
        gc.collect()
    finally:
        ch.close()


def test_r_peer_frame_validity_sections(r_mizu):
    # the validity section on a foreign send: an INT column's NAs read
    # off the leaf's section (to_numpy converts, Arrow nulls), a clean
    # column is known-NA-free (no scan, a NULL bitmap)
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    src = r"""
df <- data.frame(x = c(1:299999, NA), y = 1:300000)
mizu::mizu_send(ch, df)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(60)
        d = f.to_dict()
        x = d["x"].base.to_numpy()  # the section says NAs: float64
        assert x.dtype == np.float64 and np.isnan(x[-1])
        y = d["y"].base.to_numpy()  # known-NA-free: the int32 view
        assert y.dtype == np.int32 and not y.flags.writeable
        t = pa.table(f)
        assert t.column("x").null_count == 1
        assert t.column("y").null_count == 0
    finally:
        ch.close()


def test_r_peer_seq_columned_frame_region(r_mizu):
    # an ALTREP (seq) column crosses as MIZL on a foreign handle, the
    # sender's column staying compact
    pytest.importorskip("numpy")
    src = r"""
df <- data.frame(id = 1:300000, v = runif(300000))
mizu::mizu_send(ch, df)
mizu::mizu_send(ch, length(serialize(df[[1L]], NULL)) < 1000L)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        f = ch.recv(60)
        d = f.to_dict()
        assert d["id"][:3].tolist() == [1, 2, 3]
        assert d["id"][-1] == 300000
        assert ch.recv(30) is True  # the sender is still compact
    finally:
        ch.close()


def test_r_peer_region_declines_on_r_side(r_mizu):
    # past the floor on a foreign handle: a named vector crosses as a
    # DimArray with its names (MIZU_CAP_LABELED), a closure-leafed tree
    # raises at send (no portable home); a difftime crosses as the MIZH
    # layout + blob and homes timedelta64[us]
    np = pytest.importorskip("numpy")
    src = r"""
nv <- runif(300000)
names(nv) <- paste0("n", 1:300000)
mizu::mizu_send(ch, nv)
e2 <- tryCatch({
  mizu::mizu_send(ch, as.difftime(1:300000, units = "secs"))
  "no error"
}, error = function(e) conditionMessage(e))
mizu::mizu_send(ch, e2)
e3 <- tryCatch({
  mizu::mizu_send(ch, list(f = function() 1, big = runif(200000)))
  "no error"
}, error = function(e) conditionMessage(e))
mizu::mizu_send(ch, e3)
mizu::mizu_recv(ch, timeout = 60)
"""
    ch = pymizu.Channel.create(src, launcher=r_mizu)
    try:
        got = ch.recv(30)  # the named vector: one layout write + blob
        assert isinstance(got, pymizu.DimArray)
        assert got.dtype == np.dtype("f8")
        assert got.names is not None
        assert got.names[0] == "n1" and got.names[-1] == "n300000"
        got = ch.recv(30)  # the difftime: one layout write, an owned copy
        assert got.dtype == np.dtype("m8[us]")
        assert got[0] == np.timedelta64(1, "s")
        assert got[-1] == np.timedelta64(299999 + 1, "s")
        assert ch.recv(30) == "no error"
        assert "not portable" in ch.recv(30)
    finally:
        ch.close()


def _pl_from_arrow_frame(pl, f):
    """DataFrame off a frame's Arrow stream: polars >= 2.0 hands a
    stream-only producer back as a struct Series — unnest restores the
    columns (still zero-copy, the fields alias the same buffers)."""
    pf = pl.from_arrow(f)
    return pf.struct.unnest() if isinstance(pf, pl.Series) else pf


def _polars_col_buffers(pf):
    """Each column's ArrowArray buffer pointers off the polars frame's
    own __arrow_c_stream__ export (the zero-copy aliasing assertion)."""
    import ctypes

    class ArrowArrayStream(ctypes.Structure):
        _fields_ = [
            (n, ctypes.c_void_p)
            for n in (
                "get_schema",
                "get_next",
                "get_last_error",
                "release",
                "private_data",
            )
        ]

    class ArrowArray(ctypes.Structure):
        pass

    ArrowArray._fields_ = [
        ("length", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("buffers", ctypes.POINTER(ctypes.c_void_p)),
        ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
        ("dictionary", ctypes.POINTER(ArrowArray)),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.restype = ctypes.c_void_p
    get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    # keep the capsule alive while its stream pointer is borrowed
    cap = pf.__arrow_c_stream__()
    addr = get_ptr(cap, b"arrow_array_stream")
    stream = ArrowArrayStream.from_address(addr)
    get_next = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.POINTER(ArrowArrayStream),
        ctypes.POINTER(ArrowArray),
    )(stream.get_next)
    arr = ArrowArray()
    # polars' stream is single-shot: exactly one get_next, no get_schema
    try:
        assert get_next(ctypes.byref(stream), ctypes.byref(arr)) == 0
        out = []
        for i in range(arr.n_children):
            child = arr.children[i].contents
            out.append([child.buffers[j] for j in range(child.n_buffers)])
        return out
    finally:
        if arr.release:
            ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))(arr.release)(
                ctypes.byref(arr)
            )


# Attributed layouts Python -> R (the MIZL frame writer) and
# the export-provenance REF on the round trip.


R_FRAME_READ = r"""
df <- mizu::mizu_recv(ch, timeout = 60)
res <- c(
  is.data.frame(df) && nrow(df) == 300000L && ncol(df) == 4L,
  identical(names(df), c("i", "x", "s", "f")),
  is.integer(df[["i"]]) && is.double(df[["x"]]) &&
    is.character(df[["s"]]) && is.factor(df[["f"]]),
  sum(is.na(df[["i"]])) == 30000L && sum(is.na(df[["x"]])) == 30000L,
  sum(is.na(df[["s"]])) == 30000L && sum(is.na(df[["f"]])) == 30000L,
  identical(levels(df[["f"]]), c("v", "w", "u")),   # first-seen order
  identical(df[["i"]][1:4], c(NA_integer_, 1:3)),
  identical(df[["x"]][2], 0.5),
  identical(df[["s"]][1:3], c(NA, "s1", "s2"))
)
mizu::mizu_send(ch, res)
"""


def test_py_peer_polars_frame_to_dataframe(r_mizu):
    # a polars frame past the floor stages as one MIZL region (string_view
    # columns gathered): R reads a data.frame
    pl = pytest.importorskip("polars")
    n = 300000
    ch = pymizu.Channel.create(R_FRAME_READ, launcher=r_mizu)
    try:
        ch.send(
            pl.DataFrame(
                {
                    "i": pl.Series(
                        [None if k % 10 == 0 else k for k in range(n)],
                        dtype=pl.Int32,
                    ),
                    "x": pl.Series(
                        [None if k % 10 == 0 else k * 0.5 for k in range(n)],
                        dtype=pl.Float64,
                    ),
                    "s": pl.Series(
                        [
                            None if k % 10 == 0 else f"s{k % 100}"
                            for k in range(n)
                        ],
                        dtype=pl.String,
                    ),
                    "f": pl.Series(
                        [
                            None if k % 10 == 0 else ["u", "v", "w"][k % 3]
                            for k in range(n)
                        ],
                        dtype=pl.Categorical,
                    ),
                }
            )
        )
        assert all(ch.recv(60))
    finally:
        ch.close()


R_FRAME_READ2 = r"""
df <- mizu::mizu_recv(ch, timeout = 60)
res <- c(
  is.data.frame(df) && nrow(df) == 200000L,
  bit64::is.integer64(df[["l"]]),
  inherits(df[["d"]], "Date"),
  inherits(df[["p"]], "POSIXct") && attr(df[["p"]], "tzone") == "UTC",
  is.factor(df[["f"]]) && identical(levels(df[["f"]]), c("a", "b")),
  sum(is.na(df[["d"]])) == 20000L,
  identical(df[["l"]][1:3], bit64::as.integer64(1:3)),
  identical(df[["d"]][2], as.Date("2020-01-02")),
  identical(df[["f"]][1:3], factor(c("a", "b", "a"), levels = c("a", "b")))
)
mizu::mizu_send(ch, res)
"""


def test_py_peer_pyarrow_frame_kinds(r_mizu):
    pa = pytest.importorskip("pyarrow")
    import datetime

    n = 200000
    ch = pymizu.Channel.create(R_FRAME_READ2, launcher=r_mizu)
    try:
        ch.send(
            pa.table(
                {
                    "l": pa.array([k + 1 for k in range(n)], type=pa.int64()),
                    "d": pa.array(
                        [
                            None
                            if k % 10 == 0
                            else datetime.date(2020, 1, 1)
                            + datetime.timedelta(days=k)
                            for k in range(n)
                        ],
                        type=pa.date32(),
                    ),
                    "p": pa.array(
                        [
                            datetime.datetime(2021, 1, 1)
                            + datetime.timedelta(seconds=k)
                            for k in range(n)
                        ],
                        type=pa.timestamp("us"),
                    ),
                    "f": pa.array(
                        [["a", "b"][k % 2] for k in range(n)], type=pa.string()
                    ).dictionary_encode(),
                }
            )
        )
        assert all(ch.recv(60))
    finally:
        ch.close()


R_FRAME_RELAY = r"""
df <- data.frame(i = 1:300000, x = runif(300000),
                 l = bit64::as.integer64(1:300000))
mizu::mizu_send(ch, df)
y <- mizu::mizu_recv(ch, timeout = 60)   # the re-sent frame
rc <- .Call(mizu:::mizu_zc_refcount, y)
mizu::mizu_send(ch, c(rc[[1]] >= 2L, rc[[2]] %% 2L == 1L, identical(y, df)))
"""


def test_py_peer_frame_relay_refs_unmodified(r_mizu):
    # R -> polars -> R of an unmodified fixed-width frame: the return hop
    # is a REF naming R's own region (the provenance record), so R reads a
    # REFHELD view of it, identical() to what it sent
    pl = pytest.importorskip("polars")
    ch = pymizu.Channel.create(R_FRAME_RELAY, launcher=r_mizu)
    try:
        f = ch.recv(60)
        df = pl.DataFrame(f)
        assert ch.send(df) is None
        # the REF emit marked the region (the refcount delta races R's
        # producer-loan reap; the flag is the deterministic read)
        assert (
            f.to_dict()["i"].base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
        )  # REFHELD
        assert all(ch.recv(60))
    finally:
        ch.close()


R_FRAME_RELAY_MOD = r"""
df <- data.frame(i = 1:300000, x = runif(300000))
mizu::mizu_send(ch, df)
y <- mizu::mizu_recv(ch, timeout = 60)
want <- df[-nrow(df), ]
mizu::mizu_send(ch, c(is.data.frame(y), nrow(y) == nrow(want),
                      identical(y, want)))
"""


def test_py_peer_frame_relay_modified_copies(r_mizu):
    # a modified frame (head) fails the record: the MIZL write, the
    # modified values arriving — never the original region
    pl = pytest.importorskip("polars")
    ch = pymizu.Channel.create(R_FRAME_RELAY_MOD, launcher=r_mizu)
    try:
        f = ch.recv(60)
        df = pl.DataFrame(f)
        flags0 = f.to_dict()["i"].base.flags
        assert ch.send(df.head(299999)) is None
        assert f.to_dict()["i"].base.flags == flags0  # no REF emit
        assert all(ch.recv(60))
    finally:
        ch.close()


R_FRAME_RELAY_ONE_COMPUTED = r"""
df <- data.frame(i = 1:300000, x = runif(300000), l = 1:300000)
mizu::mizu_send(ch, df)
y <- mizu::mizu_recv(ch, timeout = 60)
nm <- .Call(mizu:::mizu_zc_view_name, y[["i"]])
rc <- .Call(mizu:::mizu_zc_refcount, y[["i"]])
mizu::mizu_send(ch, c(
  grepl("[", nm, fixed = TRUE),        # a remote leaf over df's own region
  rc[[1]] >= 2L, rc[[2]] %% 2L == 1L,  # counted, REFHELD
  identical(y[["i"]], df[["i"]]),
  identical(y[["l"]], df[["l"]]),
  identical(y[["x"]], 2 * df[["x"]])
))
"""


def test_py_peer_frame_relay_one_computed_remote_leaves(r_mizu):
    # R -> polars (one computed column) -> R: the unmodified columns
    # cross back as remote leaves (directory tag 33) over R's own region
    # — R reads views of it; the computed column a layout leaf
    pl = pytest.importorskip("polars")
    ch = pymizu.Channel.create(R_FRAME_RELAY_ONE_COMPUTED, launcher=r_mizu)
    try:
        f = ch.recv(60)
        df = pl.DataFrame(f).with_columns((pl.col("x") * 2).alias("x"))
        assert ch.send(df) is None
        # the REFHELD store rides the send (deterministic); the values and
        # the aliasing are R's assertions
        assert f.to_dict()["i"].base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
        assert all(ch.recv(60))
    finally:
        ch.close()


R_VIEW_COLUMN_FRAME = r"""
x <- runif(300000)
mizu::mizu_send(ch, x)
v <- mizu::mizu_recv(ch, timeout = 60)   # the REF echo's view of x's region
df <- data.frame(a = runif(300000), b = seq_len(300000) + 0)
df[["b"]] <- v
mizu::mizu_send(ch, df)
mizu::mizu_send(ch, identical(v, x))
"""


def test_py_peer_frame_with_view_column_remote_leaf(r_mizu):
    # R stages a frame whose column is a received view — the column
    # crosses as a remote leaf (directory tag 33), the production caller
    # of the frame path's per-column hold
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_VIEW_COLUMN_FRAME, launcher=r_mizu)
    try:
        x = ch.recv(60)
        ch.send(x)  # the REF echo: v resolves to a view of x's region
        f = ch.recv(60)
        d = f.to_dict()
        # the remote column's region word is x's own (the aliasing
        # proof), REFHELD from R's emit hook; the word still moves under
        # R's producer-loan reap here, so read until it quiesces
        deadline = time.monotonic() + 10
        while True:
            rb, rx = d["b"].base.refcount, x.base.refcount
            if rb == rx or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        assert rb == rx
        assert x.base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
        assert d["b"].dtype == np.float64
        assert d["b"][0:3].tolist() == x[0:3].tolist()
        assert d["a"].dtype == np.float64
        assert ch.recv(60) is True
    finally:
        ch.close()


R_VIEW_COLUMN_FRAME_NA = r"""
x <- runif(300000)
x[5] <- NA
mizu::mizu_send(ch, x)
v <- mizu::mizu_recv(ch, timeout = 60)   # the REF echo's view of x's region
df <- data.frame(a = runif(300000), b = seq_len(300000) + 0)
df[["b"]] <- v
mizu::mizu_send(ch, df)
mizu::mizu_recv(ch, timeout = 60)
"""


def test_py_peer_frame_remote_column_lazy_bitmap_free(r_mizu):
    # the {0, 0}-claimed remote column carries a real NA: the Arrow
    # export scans the sentinels and builds the borrowed column's bitmap
    # lazily — freed in-process when a promptly released consumer and the
    # frame both let go (pyarrow's tables pin the release chain)
    import ctypes

    from tests.helpers import _ArrowArray, _ArrowArrayStream, _ArrowSchema

    ch = pymizu.Channel.create(R_VIEW_COLUMN_FRAME_NA, launcher=r_mizu)
    try:
        x = ch.recv(60)
        assert ch.send(x) is None
        f = ch.recv(60)
        cap = f.__arrow_c_stream__()
        get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
        get_ptr.restype = ctypes.c_void_p
        get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
        addr = get_ptr(cap, b"arrow_array_stream")
        st = _ArrowArrayStream.from_address(addr)
        schema = _ArrowSchema()
        assert st.get_schema(addr, ctypes.byref(schema)) == 0
        assert schema.n_children == 2
        schema.release(ctypes.byref(schema))
        nulls = {}
        while True:
            arr = _ArrowArray()
            assert st.get_next(addr, ctypes.byref(arr)) == 0
            if not arr.release:
                break
            for i in range(arr.n_children):
                kid = arr.children[i].contents
                nulls[i] = nulls.get(i, 0) + kid.null_count
            arr.release(ctypes.byref(arr))
        st.release(addr)
        assert nulls == {0: 0, 1: 1}  # the scanned bitmap: x[5] was NA
        del cap, f, x
        gc.collect()
        ch.send(b"")
    finally:
        ch.close()


R_FRAME_REFS = r"""
df <- data.frame(i = 1:300000, s = rep(c("a", "b", NA), 100000),
                 f = factor(rep(c("u", "v"), 150000)),
                 stringsAsFactors = FALSE)
mizu::mizu_send(ch, df)
y <- mizu::mizu_recv(ch, timeout = 60)
rc <- .Call(mizu:::mizu_zc_refcount, y)
mizu::mizu_send(ch, c(rc[[1]] >= 2L, rc[[2]] %% 2L == 1L, identical(y, df)))
"""


def test_py_peer_frame_resend_refs(r_mizu):
    # the received region-backed Frame re-sent whole is the REF route
    # (string and factor columns included): R reads its own region back
    ch = pymizu.Channel.create(R_FRAME_REFS, launcher=r_mizu)
    try:
        f = ch.recv(60)
        assert ch.send(f) is None
        assert all(ch.recv(60))
    finally:
        ch.close()


def test_py_peer_pyarrow_relay_refs_strings(r_mizu):
    # pyarrow hands back every exported buffer, string and dictionary
    # columns included, so its unmodified round trip REFs the whole frame
    pa = pytest.importorskip("pyarrow")
    ch = pymizu.Channel.create(R_FRAME_REFS, launcher=r_mizu)
    try:
        f = ch.recv(60)
        t = pa.table(f)
        assert ch.send(t) is None
        assert (
            f.to_dict()["i"].base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
        )  # REFHELD
        assert all(ch.recv(60))
    finally:
        ch.close()


R_NESTED_FRAME_REF = r"""
n <- 20000L
df <- data.frame(d = as.Date(seq_len(n), origin = "1970-01-01"))
attr(df, "row.names") <- seq_len(n) + 1L
mizu::mizu_send(ch, list(payload = df))
y <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, identical(y, df))
"""


def test_py_peer_nested_frame_resend_copies(r_mizu):
    pa = pytest.importorskip("pyarrow")
    ch = pymizu.Channel.create(R_NESTED_FRAME_REF, launcher=r_mizu)
    try:
        f = ch.recv(60)["payload"]
        exported = pa.table(f)
        assert exported.num_rows == 20000
        assert ch.send(f) is None
        assert ch.recv(60)
    finally:
        ch.close()


R_FRAME_STR_RELAY = r"""
df <- data.frame(i = 1:300000, s = rep(c("a", "b", NA), 100000),
                 stringsAsFactors = FALSE)
mizu::mizu_send(ch, df)
y <- mizu::mizu_recv(ch, timeout = 60)
rc <- .Call(mizu:::mizu_zc_refcount, y)
mizu::mizu_send(ch, c(rc[[1]] >= 2L, rc[[2]] %% 2L == 1L, identical(y, df)))
"""


def test_py_peer_polars_relay_refs_strings(r_mizu):
    # polars re-views the string column as string_view; verified
    # read-only against the export record (short strings by value, the
    # null set by bitmap equality), the unmodified round trip REFs — R
    # reads its own region back. (R_FRAME_REFS's factor never matches a
    # polars re-export, so this source keeps i + s only.)
    pl = pytest.importorskip("polars")
    ch = pymizu.Channel.create(R_FRAME_STR_RELAY, launcher=r_mizu)
    try:
        f = ch.recv(60)
        df = pl.DataFrame(f)
        assert ch.send(df) is None
        assert (
            f.to_dict()["i"].base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
        )  # REFHELD
        assert all(ch.recv(60))
    finally:
        ch.close()


R_FRAME_STR_RELAY_ONE_COMPUTED = r"""
df <- data.frame(i = 1:300000, x = runif(300000),
                 s = sprintf("long-string-value-%d", 1:300000),
                 stringsAsFactors = FALSE)
mizu::mizu_send(ch, df)
y <- mizu::mizu_recv(ch, timeout = 60)
base <- function(v) sub("\\[.*$", "", .Call(mizu:::mizu_zc_view_name, v))
mizu::mizu_send(ch, c(
  # s a remote leaf over df's own region — the same region as i's (a
  # layout leaf of the new region carries a different base name)
  identical(base(y[["s"]]), base(y[["i"]])),
  identical(y[["i"]], df[["i"]]),
  identical(y[["s"]], df[["s"]]),
  identical(y[["x"]], 2 * df[["x"]])
))
"""


def test_py_peer_polars_relay_string_remote_leaf(r_mizu):
    # the re-viewed long-string column
    # (the pointer half of the verification) crosses as a remote leaf,
    # the computed column a layout leaf
    pl = pytest.importorskip("polars")
    ch = pymizu.Channel.create(R_FRAME_STR_RELAY_ONE_COMPUTED, launcher=r_mizu)
    try:
        f = ch.recv(60)
        df = pl.DataFrame(f).with_columns((pl.col("x") * 2).alias("x"))
        assert ch.send(df) is None
        assert (
            f.to_dict()["i"].base.flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 1
        )  # REFHELD
        assert all(ch.recv(60))
    finally:
        ch.close()


R_MALFORMED_TREE_SHAPES = r"""
N <- 100000
# an NA name on a named list: R's write gate passes it (duplicate names
# are the gate's refusal), the view tier's re-check declines
mizu::mizu_send(ch, stats::setNames(list(runif(N), runif(N)), c("a", NA)))
# an attributed list root: no portable home, never a silent drop
mizu::mizu_send(ch, structure(list(runif(N), runif(N)), foo = "bar"))
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_r_peer_malformed_tree_shapes(r_mizu):
    ch = pymizu.Channel.create(R_MALFORMED_TREE_SHAPES, launcher=r_mizu)
    try:
        with pytest.raises(pymizu.MizuError, match="an NA name"):
            ch.recv(60)
        with pytest.raises(pymizu.MizuError, match="attributed list"):
            ch.recv(60)
    finally:
        ch.close()


R_PATH_VIEW_TEN = r"""
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_send(ch, x[[10]])
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_r_peer_path_view_two_digit_index(r_mizu):
    # an element view at a two-digit path: the identifier's digit loop
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_PATH_VIEW_TEN, launcher=r_mizu)
    try:
        big = np.arange(10000)
        assert ch.send([big + k for k in range(10)]) is None
        e = ch.recv(30)
        assert type(e.base).__name__ == "_ShmView"
        assert np.array_equal(np.asarray(e), big + 9)
    finally:
        ch.close()


# --- tensors -----------------------------------------------------------------


class _DLPackOnly:
    """A tensor producer that needs no torch."""

    def __init__(self, array):
        self._array = array

    def __dlpack__(self, **kwargs):
        return self._array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()


@pytest.fixture(scope="module")
def r_torch(r_mizu):
    """The R peer's torch package, with libtorch installed."""
    probe = subprocess.run(
        [
            "Rscript",
            "-e",
            "if (!requireNamespace('torch', quietly = TRUE) || "
            "!torch::torch_is_installed()) quit('no', 1)",
        ],
        capture_output=True,
    )
    if probe.returncode != 0:
        pytest.skip("R torch with libtorch not available")
    return r_mizu


def test_r_peer_relays_a_tensor_by_reference(r_mizu):
    np = pytest.importorskip("numpy")
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    try:
        x = np.arange(20000, dtype=np.float32).reshape(100, 200)
        ch.send(_DLPackOnly(x))
        first = ch.recv(60)
        ident = _pymizu._tensor_ref(first)
        assert ident is not None
        assert _pymizu._region_zc(ident)[1] == _pymizu.MIZU_ZC_FLAG_REFHELD
        ch.send(first)
        second = ch.recv(60)
        assert _pymizu._tensor_ref(second) == ident
        assert np.array_equal(np.asarray(second), x)
    finally:
        ch.close()


def test_r_peer_echoes_torch_tensors(r_mizu):
    torch = pytest.importorskip("torch")
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    big = torch.arange(40000, dtype=torch.float32).reshape(200, 200)
    try:
        for x in (
            big,
            big.t(),
            big[:, ::3],
            big[:2, :3].t(),
            torch.tensor(2.5),
            torch.zeros(0, 3),
            torch.tensor([1.5, -2.0], dtype=torch.bfloat16),
            torch.tensor([1, 2**64 - 1], dtype=torch.uint64),
            torch.tensor([True, False]),
        ):
            ch.send(x)
            y = ch.recv(60)
            assert type(y) is torch.Tensor
            assert y.dtype == x.dtype
            assert y.shape == x.shape
            assert torch.equal(y, x)
    finally:
        ch.close()


def test_r_peer_echoes_nested_tensors(r_mizu):
    torch = pytest.importorskip("torch")
    ch = pymizu.Channel.create(R_ECHO, launcher=r_mizu)
    big = torch.arange(40000, dtype=torch.float32).reshape(200, 200)
    try:
        ch.send({"big": big, "rest": [torch.tensor(7)]})
        y = ch.recv(60)
        assert _pymizu._tensor_ref(y["big"]).endswith("[1]")
        assert torch.equal(y["big"], big)
        assert type(y["rest"][0]) is torch.Tensor
        assert y["rest"][0].item() == 7
    finally:
        ch.close()


def test_r_task_receives_a_large_tensor_by_region(r_mizu):
    np = pytest.importorskip("numpy")
    x = np.arange(40000, dtype=np.float32).reshape(200, 200)
    with pymizu.Pool.create(1, launcher=r_mizu) as pool:
        y = pool.submit(pymizu.call(source="x", x=_DLPackOnly(x))).collect(60)
        first = _pymizu._tensor_ref(y)
        assert first is not None
        assert np.array_equal(np.asarray(y), x)
        # the worker's result is the argument's region, not a second copy; a
        # memoryview because the region has no home and y's own type is one
        relay = pymizu.call(source="x", x=memoryview(np.asarray(y)))
        again = pool.submit(relay).collect(60)
        assert _pymizu._tensor_ref(again) == first


R_TORCH_IN_PLACE = """
x <- mizu::mizu_recv(ch, timeout = 60)
mizu::mizu_as_torch(x)$mul_(2)
mizu::mizu_send(ch, x)
mizu::mizu_send(ch, mizu::mizu_as_torch(x)$t())
mizu::mizu_send(ch, torch::torch_tensor(matrix(1:6, 2L)))
mizu::mizu_send(ch, list(a = torch::torch_ones(200, 200), b = 1:3))
mizu::mizu_recv(ch, timeout = 60)   # stay alive while the consumer reads
"""


def test_r_torch_peer(r_torch):
    torch = pytest.importorskip("torch")
    ch = pymizu.Channel.create(R_TORCH_IN_PLACE, launcher=r_torch)
    x = torch.arange(40000, dtype=torch.float32).reshape(200, 200)
    want = x * 2
    try:
        ch.send(x)
        y = ch.recv(60)
        assert torch.equal(y, want)
        assert x[0, 1] == 1  # the sender's own tensor is not the region
        assert torch.equal(ch.recv(60), want.t())
        small = ch.recv(60)
        assert small.dtype == torch.int64
        assert small.tolist() == [[1, 3, 5], [2, 4, 6]]
        tree = ch.recv(60)
        assert type(tree["a"]) is torch.Tensor
        assert torch.equal(tree["a"], torch.ones(200, 200))
        assert list(tree["b"]) == [1, 2, 3]
        ch.send(0)
    finally:
        ch.close()
