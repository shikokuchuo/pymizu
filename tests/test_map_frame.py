"""Pool.map over a Frame's columns: the native path (a region-backed input
Frame the runners receive by name, written at most once), the
descriptor-carried path for a Frame that gets no input region, the prepared
replacement rules, the guards, and the input region's lifetime — over real
spawned workers."""

import gc
import os
import struct
import subprocess
import sys

import pytest
from tests.helpers import (
    CAPS_R_REF,
    col_ctx_gets,
    col_fail_first,
    col_len,
    col_rand,
    col_report,
    col_sleep,
    col_sum,
    col_write,
    foreign_pair,
    identity,
    rand_elt,
    sleep_ident,
    square,
    wait_until,
    wait_workers_idle,
)

import pymizu
from pymizu import _map, _pymizu

pa = pytest.importorskip("pyarrow", reason="the test frames are Arrow-built")
np = pytest.importorskip("numpy")

# rows that put every test column past the zero-copy floor on its own
N = _pymizu.MIZU_ZC_FLOOR // 4 + 1


@pytest.fixture
def pool():
    p = pymizu.Pool.create(2)
    yield p
    p.stop()


def mixed_table(n=N):
    return pa.table(
        {
            "i": pa.array(range(n), type=pa.int32()),
            "x": pa.array(
                [None if k % 7 == 0 else k * 0.5 for k in range(n)],
                type=pa.float64(),
            ),
            "s": pa.array(
                [None if k % 5 == 0 else f"s{k % 13}" for k in range(n)]
            ),
            "f": pa.array(
                [["u", "v", "w"][k % 3] for k in range(n)]
            ).dictionary_encode(),
            "l": pa.array(range(n), type=pa.int64()),
        }
    )


def other_table(n=N):
    """Five columns again, with other kinds and string geometry."""
    return pa.table(
        {
            "t": pa.array([f"a longer string {k}" for k in range(n)]),
            "y": pa.array([k * 0.25 for k in range(n)], type=pa.float64()),
            "k": pa.array(range(n, 2 * n), type=pa.int64()),
            "u": pa.array(["only"] * n).dictionary_encode(),
            "z": pa.array([None if k % 3 else k for k in range(n)]),
        }
    )


def numeric_table(ncols=6, n=N):
    return pa.table(
        {f"c{j}": np.arange(n, dtype=np.float64) + j for j in range(ncols)}
    )


def frame(table):
    return pymizu.Frame.from_arrow(table)


def local_report(f):
    return [col_report(v) for v in f.to_dict().values()]


def region_of(f):
    return _pymizu._frame_debug(f)["region"]


def flush(pool):
    """A runner task pins the input Frame until its result slot releases:
    at the submitter's next submit once the task is collected, or, for a
    runner the map cancelled unclaimed, when that slot is next reused
    after a worker has consumed the cancel. Each flush is one submit."""
    assert pool.submit(square, 3).collect(timeout=10) == 9


def wait_released(pool, released):
    """Flush until `released()`: the pins of a settled run go within a
    pass or two over this submitter's result slots."""

    def flushed():
        flush(pool)
        return released()

    wait_until(flushed, 20, "an input Frame is still pinned")


def wait_gone(pool, name):
    """The input region's name stops resolving once its last holder (the
    run, the prepared map, the runner pins) lets go. A Windows mapping has
    no name to unlink while a worker still maps it: there the live count
    of creator mappings is the check."""
    if os.name != "nt":
        wait_released(pool, lambda: _pymizu._region_zc(name) is None)


def wait_no_inputs(pool):
    wait_released(pool, lambda: _pymizu._frame_inputs_live() == 0)


def region_backed(pool, table):
    """The table as a worker's result: a region-backed root Frame, settled
    to this process's one loan (the producing worker lets its own go once
    it sees the result collected)."""
    rb = pool.submit(identity, frame(table)).collect(timeout=10)
    flush(pool)
    wait_until(lambda: region_of(rb)[1] == 1, 10, "the producer kept a loan")
    return rb


@pytest.fixture
def inputs(monkeypatch):
    """Every `_frame_input` call's (argument, result) pair."""
    calls = []
    inner = _pymizu._frame_input

    def spy(f, inline_max):
        out = inner(f, inline_max)
        calls.append((f, out))
        return out

    monkeypatch.setattr(_map._pymizu, "_frame_input", spy)
    return calls


# Values and element forms ----------------------------------------------


def test_frame_map_columns_in_order(pool):
    # one element per column, in column order, each in the region form a
    # region-backed Frame's own to_dict() gives
    f = frame(mixed_table())
    want = local_report(pool.submit(identity, f).collect(timeout=10))
    m = pool.map(col_report, f)
    assert m.n == 5 and m.kind == "region"
    got = m.collect(timeout=10)
    assert got == want
    # numeric columns are read-only views of the shared pages; strings and
    # factors materialize
    assert got[0][:3] == ("_ShmView", False, "int32")
    assert got[0][3][:3] == [0, 1, 2]
    assert got[1][:3] == ("_ShmView", False, "float64")
    assert got[1][3][:3] == [None, 0.5, 1.0]
    assert got[2][0] == "list" and got[2][3][:3] == [None, "s1", "s2"]
    assert got[3][0] == "list" and got[3][3][:3] == ["u", "v", "w"]
    assert got[4][:3] == ("_ShmView", False, "int64")


def test_frame_map_views_refuse_writes(pool):
    f = frame(numeric_table(3))
    assert pool.map(col_write, f).collect(timeout=10) == ["ValueError"] * 3
    # a descriptor-carried frame's elements are private copies
    small = frame(numeric_table(3, 8))
    assert pool.map(col_write, small).collect(timeout=10) == [None] * 3


def test_frame_map_chunks(pool):
    f = frame(numeric_table(6))
    for n_chunks, n_morsels in ((6, 6), (3, 3), (4, 3), (1, 1)):
        m = pool.map(col_len, f, n_chunks=n_chunks)
        assert _pymizu._map_header(m.capsule)["n_morsels"] == n_morsels
        assert m.collect(timeout=10) == [N] * 6


def test_frame_map_seed_is_per_column_index(pool):
    f = frame(numeric_table(6))
    want = pool.map(rand_elt, range(6), seed=11).collect(timeout=10)
    for n_chunks in (None, 1, 2, 6):
        got = pool.map(col_rand, f, seed=11, n_chunks=n_chunks).collect(
            timeout=10
        )
        assert got == [(N, v) for v in want]
    with pymizu.Pool.create(1) as one:
        got = one.map(col_rand, f, seed=11).collect(timeout=10)
    assert got == [(N, v) for v in want]
    shifted = pool.map(col_rand, f, seed=(11, 2)).collect(timeout=10)
    assert [v for _, v in shifted[:4]] == want[2:]


def test_frame_map_seed_offset_past_int64_keeps_the_frame_by_name(pool):
    # the task codec has no int past int64: that seed crosses as its own
    # pickle, so the runner's Frame still arrives region-backed
    f = frame(numeric_table(3))
    got = pool.map(col_report, f, seed=(5, 2**63 + 1)).collect(timeout=10)
    assert [r[0] for r in got] == ["_ShmView"] * 3


def test_frame_map_template_and_view(pool):
    f = frame(numeric_table(4))
    want = [float(np.arange(N).sum()) + j * N for j in range(4)]
    out = pool.map(col_sum, f, template=np.empty(1)).collect(timeout=10)
    assert out.tolist() == want
    m = pool.map(col_sum, f, template=np.empty(1), collect="view")
    name = region_of(m.xframe)[0]
    view = m.collect(timeout=10)
    assert not view.flags.writeable and view.tolist() == want
    # the view owns the map region; the input region is not the view's
    wait_gone(pool, name)
    assert view.tolist() == want


def test_frame_map_errors_carry_the_column_index(pool):
    f = frame(numeric_table(5))
    with pytest.raises(pymizu.TaskError) as ei:
        pool.map(col_fail_first, f, args=(3.0,), n_chunks=5).collect(
            timeout=10
        )
    assert ei.value.index == 3 and ei.value.remote_type == "ValueError"
    small = frame(numeric_table(5, 8))
    with pytest.raises(pymizu.TaskError) as ei:
        pool.map(col_fail_first, small, args=(2.0,)).collect(timeout=10)
    assert ei.value.index == 2


# The two forms -----------------------------------------------------------


def test_fresh_frame_is_written_once_and_shared(pool, inputs):
    f = frame(mixed_table())
    live0 = _pymizu._frame_inputs_live()
    m = pool.map(col_report, f, n_chunks=5)
    assert len(inputs) == 1 and inputs[0][0] is f
    xin = inputs[0][1]
    assert m.xframe is xin and xin is not f
    dbg = _pymizu._frame_debug(xin)
    # the root Frame alone owns the region's name and producer loan; the
    # region holds local leaves only
    assert dbg["creator"] and dbg["nholds"] == 0
    name = dbg["region"][0]
    assert _pymizu._frame_inputs_live() == live0 + 1
    del xin, dbg
    got = m.collect(timeout=10)
    assert len(m.handles) == 2  # both runners rode the one region
    assert [r[0] for r in got] == ["_ShmView", "_ShmView", "list", "list"] + [
        "_ShmView"
    ]
    assert m.xframe is None
    inputs.clear()
    wait_gone(pool, name)
    wait_released(pool, lambda: _pymizu._frame_inputs_live() == live0)


def test_region_backed_frame_is_reused_by_name(pool, inputs):
    rb = region_backed(pool, mixed_table())
    name = region_of(rb)[0]
    live0 = _pymizu._frame_inputs_live()
    m = pool.map(col_report, rb)
    assert m.xframe is rb and inputs[0][1] is rb
    assert not _pymizu._frame_debug(rb)["creator"]
    assert _pymizu._frame_inputs_live() == live0
    assert m.collect(timeout=10) == local_report(rb)
    # no write, no unlink: the region is still the caller's
    assert region_of(rb)[0] == name
    wait_workers_idle(pool)
    wait_released(pool, lambda: region_of(rb)[1] == 1)


def test_small_frame_takes_the_blob_path(pool, inputs):
    f = frame(pa.table({"a": [1.5, None], "s": ["x", None]}))
    m = pool.map(col_report, f)
    assert m.kind == "blob" and m.xframe is None
    assert inputs[0][1] is None
    assert m.collect(timeout=10) == local_report(f)
    assert _pymizu._frame_inputs_live() == 0


def count_reduces(monkeypatch):
    counts = [0]
    inner = _map._FrameCols.__reduce__

    def reduce(self):
        counts[0] += 1
        return inner(self)

    monkeypatch.setattr(_map._FrameCols, "__reduce__", reduce)
    return counts


def test_below_floor_frame_rides_the_descriptor_once(pool, monkeypatch):
    # past the inline budget, below the zero-copy floor: one descriptor
    # pickle shared by every worker context, no input region
    counts = count_reduces(monkeypatch)
    f = frame(mixed_table(400))
    m = pool.map(col_report, f, n_chunks=5)
    assert m.kind == "region" and m.xframe is None
    assert counts[0] == 1
    assert m.collect(timeout=10) == local_report(f)
    assert _pymizu._frame_inputs_live() == 0


def test_complex_frame_rides_the_descriptor_once(pool, monkeypatch):
    # past the floor, but a complex column has no region form: the export
    # declines and the whole frame is descriptor-carried
    counts = count_reduces(monkeypatch)
    n = 4096
    f = _pymizu._frame_rebuild(
        ["z", "i"],
        [("Z", [complex(k, -k) for k in range(n)]), ("i", list(range(n)))],
        None,
    )
    m = pool.map(col_report, f)
    assert m.kind == "region" and m.xframe is None
    assert counts[0] == 1
    got = m.collect(timeout=10)
    assert got == local_report(f)
    assert got[0][2] == "complex128" and got[0][3][1] == complex(1, -1)
    assert _pymizu._frame_inputs_live() == 0


def test_int32_nulls_dtype_either_side_of_the_floor(pool):
    # to_dict()'s matrix, visible to fn: a region column keeps int32 with
    # the NA sentinel in place, a copy widens to float64 with NaN
    def table(n):
        return pa.table({"i": pa.array([None] + list(range(n)), pa.int32())})

    big = pool.map(col_report, frame(table(2 * N))).collect(timeout=10)
    assert big[0][:3] == ("_ShmView", False, "int32")
    assert big[0][3][:2] == [-(2**31), 0]
    small = pool.map(col_report, frame(table(8))).collect(timeout=10)
    assert small[0][2] == "float64" and small[0][3][:2] == [None, 0.0]


def test_numpyless_workers_build_their_own_elements(tmp_path):
    # the submitter cannot know its workers' environment: both forms cross
    # numpy-free and the worker builds each element itself
    (tmp_path / "numpy.py").write_text(
        'raise ImportError("numpy blocked by test")\n'
    )

    def launcher(token, slot):
        env = dict(os.environ)
        prev = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            str(tmp_path) if not prev else str(tmp_path) + os.pathsep + prev
        )
        return subprocess.Popen(
            [sys.executable, "-m", "pymizu.worker", token, str(slot)],
            env=env,
        )

    p = pymizu.Pool.create(2, launcher=launcher)
    try:
        big = p.map(col_report, frame(numeric_table(3))).collect(timeout=30)
        assert [r[0] for r in big] == ["_ShmView"] * 3
        assert big[1][3][:3] == [1.0, 2.0, 3.0]
        small = p.map(col_report, frame(numeric_table(3, 8))).collect(
            timeout=30
        )
        # a copy-backed float64 column without numpy: its bytes
        assert [r[:3] for r in small] == [("memoryview", True, "B")] * 3
        assert struct.unpack("<8d", bytes(small[2][3]))[:3] == (2.0, 3.0, 4.0)
    finally:
        p.stop()


# Laziness and what a worker retains ---------------------------------------


def test_region_path_builds_each_column_once(tmp_path):
    # each column is built by the worker that claims it and by no other:
    # across all workers, every index appears exactly once per run
    path = str(tmp_path / "cols")

    def launcher(token, slot):
        code = (
            "import sys\n"
            "from tests.helpers import trace_frame_cols\n"
            f"trace_frame_cols({path!r})\n"
            "from pymizu import worker\n"
            f"sys.argv = ['pymizu.worker', {token!r}, {str(slot)!r}]\n"
            "sys.exit(worker.main())\n"
        )
        return subprocess.Popen([sys.executable, "-c", code])

    p = pymizu.Pool.create(2, launcher=launcher)
    try:
        f = frame(mixed_table())
        with p.map_prepare(col_len, f, n_chunks=5) as pm:
            for run in range(1, 3):
                assert pm.run().collect(timeout=30) == [N] * 5
                built = []
                for trace in tmp_path.glob("cols.*"):
                    built += [int(line) for line in trace.read_text().split()]
                assert sorted(built) == sorted(list(range(5)) * run)
    finally:
        p.stop()


def test_cached_context_holds_no_accessor(pool):
    # a multi-morsel map caches its worker context: a native frame map's
    # holds no element accessor, and a collected run leaves no worker count
    # on the input region
    f = frame(numeric_table(6))
    m = pool.map(col_ctx_gets, f, n_chunks=6)
    name = region_of(m.xframe)[0]
    got = m.collect(timeout=10)
    assert all(g and all(g) for g in got)
    wait_workers_idle(pool)
    # the producer loan and the root Frame's own loan: the runner pins keep
    # that Frame until the next submit
    wait_until(
        lambda: _pymizu._region_zc(name)[0] == 2, 10, "a worker kept a count"
    )
    wait_gone(pool, name)


# Self-contained fresh inputs, reused roots -------------------------------


def test_fresh_input_outlives_its_sources():
    # an adopted Frame over a region-backed Frame's Arrow export: the fresh
    # input holds local leaves only, so the producer, the export, the
    # adopted Frame and the source Frame can all go before any worker reads
    h, p = foreign_pair(caps=CAPS_R_REF)
    pool = pymizu.Pool.create(1)
    try:
        h.send(mixed_table().select(["i", "x", "l"]))
        src = p.recv(10)
        src_name = region_of(src)[0]
        table = pa.table(src).append_column("n", pa.array(range(N)))
        adopted = frame(table)
        assert any(_pymizu._frame_debug(adopted)["adopted"])
        busy = pool.submit(sleep_ident, 0.3)
        m = pool.map(col_report, adopted)
        dbg = _pymizu._frame_debug(m.xframe)
        assert dbg["creator"] and dbg["nholds"] == 0
        want = local_report(src) + [
            ("_ShmView", False, "int64", list(range(N)))
        ]
        del table, adopted, src, dbg
        gc.collect()
        # the write left nothing on the source region: no by-reference mark,
        # and no count beyond its own producer's
        rc, flags = _pymizu._region_zc(src_name)
        assert rc == 1 and flags & _pymizu.MIZU_ZC_FLAG_REFHELD == 0
        assert busy.collect(timeout=10) == 0.3
        assert m.collect(timeout=10) == want
    finally:
        pool.stop()
        p.destroy()
        h.destroy()


def test_region_root_with_remote_columns_is_reused(pool):
    # a received Frame whose unmodified columns are remote leaves over
    # another region: mapped by its own name, the remote holds intact
    pl = pytest.importorskip("polars")
    h1, p1 = foreign_pair(caps=CAPS_R_REF)
    h2, p2 = foreign_pair(caps=CAPS_R_REF)
    try:
        h1.send(mixed_table().select(["i", "x", "l"]))
        f = p1.recv(10)
        h2.send(pl.DataFrame(f).with_columns((pl.col("x") * 2).alias("x")))
        got = p2.recv(10)
        assert _pymizu._frame_debug(got)["nholds"] == 1
        name, rc0, _ = region_of(got)
        src_rc0 = region_of(f)[1]
        m = pool.map(col_report, got)
        assert m.xframe is got
        out = m.collect(timeout=10)
        assert out == local_report(got)
        assert out[0][3][:3] == [0, 1, 2] and out[2][3][:3] == [0, 1, 2]
        assert out[1][3][1:3] == [1.0, 2.0]
        assert _pymizu._frame_debug(got)["nholds"] == 1
        assert region_of(got)[0] == name
        wait_workers_idle(pool)
        wait_released(
            pool,
            lambda: region_of(got)[1] == rc0 and region_of(f)[1] == src_rc0,
        )
    finally:
        for end in (h2, p2, p1, h1):
            end.destroy()


# Prepared maps ----------------------------------------------------------


def test_prepared_runs_reuse_the_input_region(pool, inputs):
    f = frame(mixed_table())
    with pool.map_prepare(col_report, f, n_chunks=5) as pm:
        assert len(inputs) == 1
        name = region_of(pm._x)[0]
        first = pm.run().collect(timeout=10)
        staged = pm._name
        assert pm.run().collect(timeout=10) == first
        assert pm.run(seed=3).collect(timeout=10) == first
        # no further probe, input write or restage
        assert len(inputs) == 1 and pm._name == staged
        assert region_of(pm._x)[0] == name
        assert _pymizu._frame_inputs_live() == 1
    inputs.clear()
    wait_gone(pool, name)
    wait_no_inputs(pool)


def test_prepared_same_count_frame_swaps_under_the_staged_map(pool):
    # multi-morsel runs, so the workers hold a cached context for the map
    # region across the swap: a stale accessor would return f's columns
    f, g = frame(mixed_table()), frame(other_table())
    want_g = local_report(pool.submit(identity, g).collect(timeout=10))
    with pool.map_prepare(col_report, f, n_chunks=5) as pm:
        first = pm.run().collect(timeout=10)
        staged, old = pm._name, region_of(pm._x)[0]
        assert pm.run(g).collect(timeout=10) == want_g
        assert pm._name == staged  # the map region is retained
        assert region_of(pm._x)[0] != old
        wait_gone(pool, old)  # the replaced input is released
        assert pm.run().collect(timeout=10) == want_g
        assert pm.run(f).collect(timeout=10) == first
        assert pm._name == staged


def test_prepared_count_change_restages(pool):
    f = frame(numeric_table(4))
    with pool.map_prepare(col_len, f) as pm:
        assert pm.run().collect(timeout=10) == [N] * 4
        staged = pm._name
        assert pm.run(frame(numeric_table(6))).collect(timeout=10) == [N] * 6
        assert pm._name != staged


def test_prepared_form_transitions_restage(pool):
    big, small = frame(numeric_table(4)), frame(numeric_table(4, 400))
    want_big = [N] * 4
    want_small = [400] * 4
    xs = [np.arange(3.0), np.arange(5.0), np.arange(2.0), np.arange(7.0)]
    with pool.map_prepare(col_len, big, n_chunks=4) as pm:
        assert pm.run().collect(timeout=10) == want_big
        steps = [
            (small, want_small),  # native frame -> descriptor-carried
            (big, want_big),  # descriptor-carried -> native frame
            (xs, [3, 5, 2, 7]),  # frame -> non-frame
            (big, want_big),  # non-frame -> frame
            (small, want_small),
            (xs, [3, 5, 2, 7]),  # descriptor-carried frame -> non-frame
            (small, want_small),  # non-frame -> descriptor-carried frame
        ]
        for x, want in steps:
            staged = pm._name
            assert pm.run(x).collect(timeout=10) == want
            assert pm._name != staged
            assert isinstance(pm._x, _map._FrameCols) == (x is small)
    wait_no_inputs(pool)


def test_prepared_view_collect_restages_the_map_region_only(pool, inputs):
    f = frame(numeric_table(4))
    with pool.map_prepare(col_sum, f, template=np.empty(1)) as pm:
        staged = pm._name
        view = pm.run(collect="view").collect(timeout=10)
        want = view.tolist()
        assert pm.run().collect(timeout=10).tolist() == want
        assert pm._name != staged and len(inputs) == 1
        assert view.tolist() == want


def test_prepared_run_keeps_its_own_input(pool):
    f = frame(numeric_table(4))
    pm = pool.map_prepare(col_sleep, f, args=(0.05,))
    name = region_of(pm._x)[0]
    m = pm.run()
    assert m.xframe is pm._x
    pm.close()
    # the staged hold is gone; the active run's own reference remains
    assert pm._x is None and _pymizu._region_zc(name) is not None
    del m
    gc.collect()
    wait_workers_idle(pool)
    wait_gone(pool, name)
    wait_no_inputs(pool)


# Guards -----------------------------------------------------------------


def test_frame_map_guards(pool):
    f = frame(numeric_table(2, 8))
    with pytest.raises(TypeError, match="a Frame 'x' cannot stream"):
        pool.map(col_len, f, stream=True)
    with pytest.raises(TypeError, match="a Frame 'x' cannot stream"):
        pool.map_prepare(col_len, f, stream=True)
    with pytest.raises(TypeError, match="on Python workers only"):
        pool.map(pymizu.call("builtins.len"), f)
    with pytest.raises(TypeError, match="a Frame 'x' cannot starmap"):
        pool.starmap(col_len, f)
    with pool.map_prepare(col_len, [[1], [2, 3]], stream=True) as pm:
        with pytest.raises(TypeError, match="a Frame 'x' cannot stream"):
            pm.run(f)
    assert _pymizu._frame_inputs_live() == 0


def test_frame_is_not_subclassable():
    with pytest.raises(TypeError, match="not an acceptable base type"):
        type("Sub", (pymizu.Frame,), {})


def test_arrow_table_still_maps_as_an_iterable(pool, inputs):
    # only an exact Frame takes the column route
    t = numeric_table(3, 8)
    assert pool.map(len, t).collect(timeout=10) == [len(c) for c in list(t)]
    assert not inputs


# The input region's lifetime ------------------------------------------------


def test_failure_before_the_map_exists_releases_the_input(pool, inputs):
    f = frame(numeric_table(3))
    with pytest.raises(ValueError, match="not NaN"):
        pool.map(col_len, f, timeout=float("nan"))
    name = region_of(inputs[0][1])[0]
    inputs.clear()
    gc.collect()
    # nothing was submitted, so nothing pins: the unlink is immediate
    assert _pymizu._frame_inputs_live() == 0
    assert os.name == "nt" or _pymizu._region_zc(name) is None


def test_submit_timeout_releases_the_input(pool, inputs):
    f = frame(numeric_table(3))
    assert pool.map(col_len, f, timeout=0) is pymizu.TIMEOUT
    inputs.clear()
    gc.collect()
    assert _pymizu._frame_inputs_live() == 0


def test_cancel_drops_the_run_but_a_queued_runner_pins():
    # one busy worker: the runner is still queued when the map is
    # cancelled. Its task pin holds the same root Frame, so the name
    # outlives the cancel and goes only once the runner is consumed
    pool = pymizu.Pool.create(1)
    try:
        busy = pool.submit(sleep_ident, 0.3)
        m = pool.map(col_len, frame(numeric_table(3)))
        name = region_of(m.xframe)[0]
        m.cancel()
        assert m.xframe is None
        assert os.name == "nt" or _pymizu._region_zc(name) is not None
        with pytest.raises(pymizu.CancelledError):
            m.collect(timeout=10)
        assert busy.collect(timeout=10) == 0.3
        wait_workers_idle(pool)
        wait_gone(pool, name)
        wait_no_inputs(pool)
    finally:
        pool.stop()


def test_collect_timeout_releases_the_input(pool):
    m = pool.map(col_sleep, frame(numeric_table(4)), args=(0.2,), n_chunks=4)
    name = region_of(m.xframe)[0]
    assert m.collect(timeout=0.01) is pymizu.TIMEOUT
    assert m.xframe is None
    wait_workers_idle(pool)
    wait_gone(pool, name)
    wait_no_inputs(pool)


def test_dropped_map_releases_the_input(pool):
    m = pool.map(col_sleep, frame(numeric_table(4)), args=(0.05,))
    name = region_of(m.xframe)[0]
    del m
    gc.collect()
    wait_workers_idle(pool)
    wait_gone(pool, name)
    wait_no_inputs(pool)


def test_pool_stop_releases_pinned_inputs():
    pool = pymizu.Pool.create(2)
    try:
        m = pool.map(col_len, frame(numeric_table(3)))
        name = region_of(m.xframe)[0]
        assert m.collect(timeout=10) == [N] * 3
    finally:
        pool.stop()
    assert _pymizu._frame_inputs_live() == 0
    assert os.name == "nt" or _pymizu._region_zc(name) is None


def test_context_eviction_returns_every_count(pool):
    # more multi-morsel maps than a worker caches contexts for, over one
    # region-backed input: its count returns to the baseline each time
    rb = region_backed(pool, numeric_table(4))
    for _ in range(_map._CTX_CACHE_MAX + 2):
        assert pool.map(col_len, rb, n_chunks=4).collect(timeout=10) == [N] * 4
    wait_workers_idle(pool)
    wait_released(pool, lambda: region_of(rb)[1] == 1)
