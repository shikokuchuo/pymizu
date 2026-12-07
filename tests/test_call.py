import os
import pickle
import sys
import threading
import warnings

import pytest
import tests.helpers as helpers

import pymizu
from pymizu import _pymizu

CAPS_R = helpers.CAPS_R
CAPS_R_REF = helpers.CAPS_R_TASKREF


def test_call_builds_name_and_source_specs():
    spec = pymizu.call("numpy.mean", [1, 2], axis=0)
    assert spec.kind == 0
    assert spec.code == "numpy.mean"
    assert spec.args == ([1, 2],)
    assert spec.kwargs == {"axis": 0}
    src = pymizu.call(source="x + 1", x=41)
    assert src.kind == 1
    assert src.kwargs == {"x": 41}
    assert src.args == ()
    with pytest.raises(TypeError, match="exactly one"):
        pymizu.call()
    with pytest.raises(TypeError, match="exactly one"):
        pymizu.call("f", source="x")
    with pytest.raises(TypeError, match="must be str"):
        pymizu.call(1)
    assert pickle.loads(pickle.dumps(spec)).code == "numpy.mean"


def test_call_repr():
    assert repr(pymizu.call("math.sqrt", 16)) == "pymizu.call(math.sqrt, ...)"
    assert (
        repr(pymizu.call(source="x + 1")) == "pymizu.call(source='x + 1', ...)"
    )


def test_task_hooks_roundtrip():
    b = _pymizu._write_task(
        "math.sqrt", 0, (16,), {"y": 2.5}, _pymizu.MIZU_LANG_R, 30064771074
    )
    got = _pymizu._read_task(b)
    assert got == (2, 0, 30064771074, "math.sqrt", [16], {"y": 2.5})


def test_spec_bytes_arg_keeps_type_at_size():
    # exact bytes stay the bytes form past the zero-copy gate — never a
    # uint8 array
    with pymizu.Pool.create(1) as p:
        for n in (10, 100000):
            t = p.submit(pymizu.call("builtins.type", b"x" * n))
            assert t.collect(timeout=15) is bytes


def test_spec_task_error_escapes_surrogates():
    # a lone surrogate in the task's error text crosses escaped, never
    # blanked
    spec = pymizu.call(source="raise ValueError('bad path: /tmp/caf\\udce9')")
    with pymizu.Pool.create(1) as p:
        t = p._h.submit(
            _pymizu._call_frame(spec, (_pymizu.MIZU_LANG_R, CAPS_R)), None
        )
        with pytest.raises(pymizu.TaskError) as ei:
            t.collect(timeout=15)
    assert "bad path: /tmp/caf" in str(ei.value)
    assert ei.value.detail


def test_spec_task_base_exception_takes_the_worker_down():
    with pymizu.Pool.create(1) as p:
        with pytest.raises(pymizu.WorkerDiedError):
            p.submit(pymizu.call("tests.helpers.raise_system_exit")).collect(
                timeout=15
            )


def test_spec_tasks_run_same_language():
    with pymizu.Pool.create(1) as p:
        t = p.submit(pymizu.call("math.sqrt", 16))
        assert t.collect() == 4.0
        t2 = p.submit(pymizu.call(source="y = x * 2\ny + 1", x=20))
        assert t2.collect() == 41
        # statements only -> None; positional args bind as _1, _2
        assert p.submit(pymizu.call(source="z = 1")).collect() is None
        t4 = p.submit(pymizu.call(None, 19, 23, source="_1 + _2"))
        assert t4.collect() == 42
        spec = pymizu.call("builtins.len", [1, 2, 3])
        assert p.submit(spec).collect() == 3
        # errors keep the rich private format same-language
        with pytest.raises(pymizu.TaskError) as ei:
            p.submit(pymizu.call("builtins.len", 1.5)).collect()
        assert ei.value.remote_type == "TypeError"
        assert ei.value.detail != ""
        with pytest.raises(TypeError, match="carries its own arguments"):
            p.submit(pymizu.call("math.sqrt", 16), 1)


def test_spec_fn_resolve_picks_up_rebind(monkeypatch):
    # spec name resolution is fresh per task off the worker's imported
    # modules: a mid-process rebind is picked up on the next submission
    h = helpers.raw_pool()
    try:
        wk = _pymizu._pool_worker_join(h.token, 0)
        loop = threading.Thread(
            target=lambda: (wk.run(), wk.leave()), daemon=True
        )
        loop.start()
        p = pymizu.Pool._wrap(h)
        # the plain callable warms the worker's identity word for the
        # spec submits
        assert p.submit(helpers.square, 2).collect(timeout=10) == 4
        assert (
            p.submit(pymizu.call("tests.helpers.identity", 1)).collect(
                timeout=10
            )
            == 1
        )
        monkeypatch.setattr(helpers, "identity", lambda x: "rebound")
        assert (
            p.submit(pymizu.call("tests.helpers.identity", 2)).collect(
                timeout=10
            )
            == "rebound"
        )
        p.stop()
        loop.join(timeout=10)
        wk.destroy()
    finally:
        h.destroy()


def test_spec_fn_resolve_miss_then_success(monkeypatch):
    # a spec task whose attribute does not yet exist errors, then
    # resolves once it does (resolution is fresh per task)
    h = helpers.raw_pool()
    try:
        wk = _pymizu._pool_worker_join(h.token, 0)
        loop = threading.Thread(
            target=lambda: (wk.run(), wk.leave()), daemon=True
        )
        loop.start()
        p = pymizu.Pool._wrap(h)
        assert p.submit(helpers.square, 2).collect(timeout=10) == 4
        with pytest.raises(pymizu.TaskError):
            p.submit(pymizu.call("tests.helpers.late_spec_fn")).collect(
                timeout=10
            )
        monkeypatch.setattr(helpers, "late_spec_fn", lambda: 42, raising=False)
        assert (
            p.submit(pymizu.call("tests.helpers.late_spec_fn")).collect(
                timeout=10
            )
            == 42
        )
        p.stop()
        loop.join(timeout=10)
        wk.destroy()
    finally:
        h.destroy()


def test_spec_task_conversion_warning_survives_the_rewrite():
    # a spec task past the inline budget rewrites its stream: the
    # conversion warning record rides the rewrite walk, so a large uint64
    # argument warns exactly once at submit
    np = pytest.importorskip("numpy")
    with pymizu.Pool.create(1) as p:
        arr = np.full(200_000, 2**63, dtype=np.uint64)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            assert (
                p.submit(pymizu.call("numpy.size", arr)).collect() == 200_000
            )
        conv = [w for w in rec if "uint64 value(s)" in str(w.message)]
        assert len(conv) == 1
        assert "200000 uint64 value(s)" in str(conv[0].message)


@pytest.mark.parametrize("kind", ["reference", "rewrite"])
def test_spec_task_conversion_warning_rolls_back(kind):
    np = pytest.importorskip("numpy")
    h = helpers.raw_pool()
    worker = _pymizu._pool_worker_join(
        h.token, 0, _ident=(_pymizu.MIZU_LANG_R, CAPS_R_REF)
    )
    pool = pymizu.Pool._wrap(h)
    try:
        if kind == "reference":
            args = (
                np.arange(40_000, dtype=np.float64),
                np.array([2**63], dtype=np.uint64),
            )
        else:
            args = (np.full(200_000, 2**63, dtype=np.uint64),)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(RuntimeWarning, match="uint64"):
                pool.submit(pymizu.call("base::identity", *args), timeout=0)
        assert h.dump()["tasks"] == []
        pool.submit(
            pymizu.call("base::length", np.arange(4, dtype=np.int64)),
            timeout=0,
        ).cancel()
    finally:
        worker.leave()
        h.destroy()


def test_pool_word_zero_and_attach_race():
    h = helpers.raw_pool()
    try:
        pool = pymizu.Pool._wrap(h)
        assert pool._h._worker_ident() is None
        with pytest.raises(pymizu.MizuError, match="no worker has joined"):
            pool.submit(pymizu.call("math.sqrt", 16))
        # a plain callable queues unchanged at word 0
        t = pool.submit(abs, -1)
        # an attached submitter reads the same word (none yet)
        att = pymizu.Pool._wrap(_pymizu._pool_attach(h.token))
        assert att._h._worker_ident() is None
        pymizu.launcher()(h.token, 0)
        # the queued private frame runs once a worker exists, and both
        # submitters read the word without re-attaching
        assert t.collect(timeout=10) == 1
        expected = (_pymizu.MIZU_LANG_PYTHON, _pymizu.MIZU_PY_CAPS)
        assert pool._h._worker_ident() == expected
        assert att._h._worker_ident() == expected
        att.destroy()
    finally:
        h.destroy()


def test_private_verbs_fail_fast_on_a_foreign_pool():
    h = helpers.raw_pool()
    try:
        _pymizu._pool_worker_join(
            h.token, 0, _ident=(_pymizu.MIZU_LANG_R, CAPS_R)
        )
        pool = pymizu.Pool._wrap(h)
        assert pool._h._worker_ident() == (_pymizu.MIZU_LANG_R, CAPS_R)
        with pytest.raises(pymizu.MizuError, match="pymizu.call"):
            pool.submit(abs, -1)
        with pytest.raises(pymizu.MizuError, match="pymizu.call"):
            pool.submit_batch([abs])
        with pytest.raises(TypeError, match="pymizu.call"):
            pool.map(abs, [-1, -2])
        with pytest.raises(TypeError, match="pymizu.call"):
            pool.map_prepare(abs, [-1, -2])
        # a spec fn passes the map guard on a foreign pool
        from pymizu import _map

        assert _map._map_check_native(pool, pymizu.call("math.sqrt")) == (
            True,
            2,
        )
        with pytest.raises(TypeError, match="qualified name"):
            pool.submit(pymizu.call("sqrt", 4))
    finally:
        h.destroy()


def test_qualifier_check_per_language():
    h = helpers.raw_pool()
    try:
        _pymizu._pool_worker_join(h.token, 0)  # Python word
        pool = pymizu.Pool._wrap(h)
        with pytest.raises(TypeError, match="qualified name"):
            pool.submit(pymizu.call("stats::quantile", [1]))
    finally:
        h.destroy()


def test_qualifier_defers_on_unknown_language():
    # an unknown worker language skips the local qualifier check: the
    # unqualified name crosses and the worker's own resolution verdict
    # comes back as the task's error stream
    h = helpers.raw_pool()
    try:
        wk = _pymizu._pool_worker_join(h.token, 0, _ident=(7, 0))
        loop = threading.Thread(
            target=lambda: (wk.run(), wk.leave()), daemon=True
        )
        loop.start()
        pool = pymizu.Pool._wrap(h)
        assert pool._h._worker_ident() == (7, 0)
        with pytest.raises(pymizu.TaskError):
            pool.submit(pymizu.call("sqrt", 4.0)).collect(timeout=10)
        pool.stop()
        loop.join(timeout=10)
        assert not loop.is_alive()
        wk.destroy()
    finally:
        h.destroy()


def test_foreign_submitter_results_errors_gate():
    with pymizu.Pool.create(1) as p:

        def submit(spec, ident=(_pymizu.MIZU_LANG_R, CAPS_R)):
            return p._h.submit(_pymizu._call_frame(spec, ident), None)

        assert submit(pymizu.call("math.sqrt", 25)).collect() == 5.0
        # an error crosses as the neutral err stream
        with pytest.raises(pymizu.TaskError) as ei:
            submit(pymizu.call(source="raise ValueError('boom')")).collect()
        assert ei.value.remote_type == "ValueError"
        assert "boom" in str(ei.value)
        # a non-portable result fails the task with an error stream
        with pytest.raises(pymizu.TaskError) as ei2:
            submit(pymizu.call(source="{1, 2, 3}")).collect()
        assert ei2.value.remote_type == "DeclinedError"
        assert "set" in str(ei2.value)
        # unknown capability bits in the submitter identity are ignored
        caps = CAPS_R | _pymizu.MIZU_CAP_TASKREF
        assert (
            submit(
                pymizu.call("math.sqrt", 36), (_pymizu.MIZU_LANG_R, caps)
            ).collect()
            == 6.0
        )
        src = (
            "import pymizu\n"
            "pool = pymizu.current_pool()\n"
            "t = pool.submit(abs, -42)\n"
            "t.collect()"
        )
        assert submit(pymizu.call(source=src)).collect() == 42


def test_collect_any_all_across_languages():
    with pymizu.Pool.create(1) as p:

        def submit(spec):
            return p._h.submit(
                _pymizu._call_frame(spec, (_pymizu.MIZU_LANG_R, CAPS_R)), None
            )

        t1 = submit(pymizu.call(source="1 + 1"))
        t2 = submit(pymizu.call(source="raise ValueError('boom')"))
        idx, value = p.collect_any([t1, t2])
        assert (idx, value) == (0, 2)
        t3 = submit(pymizu.call(source="1 + 1"))
        t4 = submit(pymizu.call(source="raise ValueError('boom')"))
        with pytest.raises(pymizu.TaskError) as ei:
            p.collect_all([t3, t4])
        assert ei.value.index == 1
        assert ei.value.remote_type == "ValueError"
        assert t3.collect() == 2


def test_a_task_targeting_another_language_mismatches():
    with pymizu.Pool.create(1) as p:
        # a hand-built stream whose target byte is R: the Python worker
        # fails it with the neutral err stream, never executes
        raw = bytes.fromhex(
            "4901"
            "12"
            "02"
            "00"
            "0000"
            "0200000007000000"
            "04"
            "01000000"
            "66"
            "0c"
            "0000000000000000"
            "0d"
            "0000000000000000"
        )
        t = p._h.submit(raw, None)
        with pytest.raises(pymizu.TaskError) as ei:
            t.collect()
        assert "task language mismatch" in str(ei.value)


def test_a_wrong_shape_task_fails_naming_the_shape():
    with pymizu.Pool.create(1) as p:
        # code as an int where kind 0 wants a string (a crafted stream)
        bad = _pymizu._write_task("f", 0, (), {}, 3, 30064771075)
        off = helpers.task_field_offsets(bad)
        assert bad[off["code"]] == 0x04
        assert bad[off["code_value"]] == ord("f")
        bad = (
            bad[: off["code"]]
            + bytes([0x02])
            + (1).to_bytes(8, "little")
            + bad[off["code_value"] + 1 :]
        )
        t = p._h.submit(bad, None)
        with pytest.raises(pymizu.TaskError) as ei:
            t.collect()
        assert "the code field is not a string" in str(ei.value)


@pytest.mark.parametrize("payload", [b"Rtask", b"Binary", b"XDR", b"ASCII"])
def test_a_foreign_private_frame_gets_the_neutral_err_stream(payload):
    with pymizu.Pool.create(1) as p:
        # literal first bytes pin the R compact codec and native serializations
        t = p._h.submit(payload, None)
        with pytest.raises(pymizu.TaskError) as ei:
            t.collect()
        assert "foreign private codec" in str(ei.value)


def test_non_portable_args_decline_at_submit():
    with pymizu.Pool.create(1) as p:
        with pytest.raises(pymizu.DeclinedError):
            p.submit(pymizu.call("builtins.repr", {1, 2, 3}))


def test_spec_on_a_channel_fails():
    h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
    try:
        with pytest.raises(pymizu.MizuError, match="through Pool.submit"):
            h.send(_pymizu._call_frame(pymizu.call("math.sqrt", 16)))
    finally:
        h.destroy()


def test_spec_ident_override_needs_a_pair():
    # the test-only identity override is validated at stage time, not by
    # the _call_frame factory
    with pymizu.Pool.create(1) as pool:
        with pytest.raises(TypeError, match="identity pair"):
            pool._h.submit(
                _pymizu._call_frame(pymizu.call("math.sqrt", 16), [2, 7])
            )


def test_spec_malformed_gates():
    # the spec components are duck-read at stage: missing attributes
    # propagate, wrong shapes are the local malformed error
    with pymizu.Pool.create(1) as pool:
        with pytest.raises(AttributeError):
            pool._h.submit(_pymizu._call_frame(object()))

    class FakeSpec:
        code = "math.sqrt"
        kind = 0
        args = ()
        kwargs = {}

    for field, value in [
        ("code", 42),
        ("code", "\ud800"),
        ("kind", -1),
        ("kind", 300),
        ("kind", "0"),
        ("args", []),
        ("kwargs", []),
    ]:
        bad = FakeSpec()
        setattr(bad, field, value)
        with pymizu.Pool.create(1) as pool:
            with pytest.raises(pymizu.MizuError, match="malformed call spec"):
                pool._h.submit(_pymizu._call_frame(bad))


def test_spec_submit_at_word_zero():
    # the C-side race guard (the facade's own gate is ahead of it)
    h = helpers.raw_pool()
    try:
        with pytest.raises(pymizu.MizuError, match="no worker has joined"):
            h.submit(_pymizu._call_frame(pymizu.call("math.sqrt", 16)))
    finally:
        h.destroy()


def test_spec_unqualified_name_fails_on_the_worker():
    # the facade validates its own specs; a duck-typed spec slips through
    # to the worker's resolver
    class FakeSpec:
        code = "nodots"
        kind = 0
        args = ()
        kwargs = {}

    with pymizu.Pool.create(1) as pool:
        with pytest.raises(pymizu.TaskError, match="not qualified"):
            pool._h.submit(_pymizu._call_frame(FakeSpec())).collect(timeout=10)


def test_spec_resolution_failures():
    with pymizu.Pool.create(1) as pool:
        with pytest.raises(pymizu.TaskError) as exc_info:
            pool.submit(pymizu.call("no_such_module_xyz.f", 1)).collect(
                timeout=10
            )
        assert exc_info.value.remote_type == "ModuleNotFoundError"
        with pytest.raises(pymizu.TaskError) as exc_info:
            pool.submit(pymizu.call("os.no_such_attr_xyz", 1)).collect(
                timeout=10
            )
        assert exc_info.value.remote_type == "AttributeError"


def test_spec_kwargs_vectorcall():
    with pymizu.Pool.create(1) as pool:
        t = pool.submit(pymizu.call("numpy.mean", [1, 2, 3], axis=0))
        assert t.collect(timeout=10) == 2.0
        t = pool.submit(pymizu.call("numpy.mean", a=[1, 2, 3]))
        assert t.collect(timeout=10) == 2.0


def test_spec_empty_call():
    with pymizu.Pool.create(1) as pool:
        assert (
            pool.submit(pymizu.call("builtins.list")).collect(timeout=10) == []
        )


def test_spec_ref_args_need_taskref():
    # a foreign pool short of the bit fails the by-reference submit
    # locally rather than losing the work to a remote error
    import numpy as np

    h = helpers.raw_pool()
    w = _pymizu._pool_worker_join(
        h.token, 0, _ident=(_pymizu.MIZU_LANG_R, CAPS_R)
    )
    try:
        a = np.arange(200_000, dtype=np.float64)
        with pytest.raises(pymizu.DeclinedError, match="by-reference"):
            h.submit(_pymizu._call_frame(pymizu.call("numpy.size", a)))
    finally:
        w.leave()
        h.destroy()


def test_spec_big_arg_crosses_by_reference():
    # the zc candidate: the task stream carries the ref, the worker reads
    # off the shared pages
    import numpy as np

    with pymizu.Pool.create(1) as pool:
        a = np.arange(200_000, dtype=np.float64)
        t = pool.submit(pymizu.call("numpy.size", a))
        assert t.collect(timeout=30) == 200_000


def test_spec_big_arg_recycles_region_with_garbage_header():
    import numpy as np

    with pymizu.Pool.create(1) as pool:
        assert pool.submit(len, {"x" * 400000}).collect(timeout=10) == 1
        a = np.arange(40000, dtype=np.float64)
        t = pool.submit(pymizu.call("numpy.size", a))
        assert t.collect(timeout=30) == 40000


def test_spec_rewrite_when_no_candidate_fits():
    # two candidates whose refs leave the stream over budget: the by-value
    # rewrite rides the reservation
    import numpy as np

    h = helpers.raw_pool()
    pymizu.launcher()(h.token, 0)
    try:
        pool = pymizu.Pool._wrap(h)
        assert pool.submit(abs, -1).collect(timeout=10) == 1  # the join
        a = np.arange(70_000, dtype=np.float64)
        b = np.arange(70_000, dtype=np.float64) * 2
        t = pool.submit(pymizu.call("numpy.add", a, b))
        out = t.collect(timeout=30)
        assert out.shape == (70_000,)
        assert out[1] == 3.0
    finally:
        h.destroy()


def test_task_run_malformed_streams():
    # the worker's task decode refusals, each crossing as the task's error
    base = _pymizu._write_task("math.sqrt", 0, (), {"a": 1, "b": 2}, 3, 7)
    off = helpers.task_field_offsets(base)
    cases = [
        (base[:3], "truncated interop stream"),
        (base[:4], "truncated interop stream"),
    ]
    b = bytearray(base)
    assert b[off["positional"]] == 0x0C
    b[off["positional"]] = 0x0D
    cases.append((bytes(b), "positional field is not a list"))
    b = bytearray(base)
    assert b[off["named"]] == 0x0D
    b[off["named"]] = 0x0C
    cases.append((bytes(b), "named field is not a dict"))
    cases.append((bytes(base[: off["key_ends"][0]]), None))
    cases.append((base + b"\x00", None))  # trailing garbage
    with pymizu.Pool.create(1) as p:
        for raw, match in cases:
            t = p._h.submit(raw, None)
            with pytest.raises(pymizu.TaskError, match=match):
                t.collect(timeout=15)


@pytest.mark.parametrize(
    "kwargs", [{}, {"x": 1}], ids=["no-keywords", "one-keyword"]
)
def test_task_run_validates_before_named_resolution(kwargs):
    raw = (
        _pymizu._write_task(
            "pymizu_missing_validation_module.fn", 0, (), kwargs, 3, 7
        )
        + b"\x00"
    )
    with pymizu.Pool.create(1) as p:
        t = p._h.submit(raw, None)
        with pytest.raises(
            pymizu.TaskError, match="bytes past the one value"
        ) as ei:
            t.collect(timeout=15)
    assert "ModuleNotFoundError" not in str(ei.value)


def test_task_run_rejects_duplicate_named_keys():
    base = _pymizu._write_task("math.sqrt", 0, (), {"a": 1, "b": 2}, 3, 7)
    off = helpers.task_field_offsets(base)
    b = bytearray(base)
    assert b[off["keys"][1]] == ord("b")
    b[off["keys"][1]] = ord("a")
    with pymizu.Pool.create(1) as p:
        t = p._h.submit(bytes(b), None)
        with pytest.raises(pymizu.TaskError, match="a duplicate dict key"):
            t.collect(timeout=15)


def test_read_task_malformed_named():
    # the same arms on the _read_task hook, plus the duplicate-key check
    base = _pymizu._write_task("math.sqrt", 0, (), {"a": 1, "b": 2}, 3, 7)
    off = helpers.task_field_offsets(base)
    with pytest.raises(pymizu.MizuError):
        _pymizu._read_task(bytes(base[: off["key_ends"][0]]))
    with pytest.raises(pymizu.MizuError):
        _pymizu._read_task(base + b"\x00")
    b = bytearray(base)
    assert b[off["keys"][1]] == ord("b")
    b[off["keys"][1]] = ord("a")
    with pytest.raises(pymizu.MizuError, match="a duplicate dict key"):
        _pymizu._read_task(bytes(b))


def test_runner_run_malformed_streams():
    # the kind-2 decode refusals: name, generation, seed, trailing bytes
    base = _pymizu._write_runner("/mizu_xyz", 0, 5, None, 3, 7)
    cases = [(base[:5], "truncated interop stream")]
    b = bytearray(base)
    b[15] = 0x02  # the name as an int
    cases.append((bytes(b), "region name is not a string"))
    b = bytearray(base)
    b[29] = 0x00  # the generation as nil
    cases.append((bytes(b), "generation is not an integer"))
    # the seed as an int
    seed_int = base[:-1] + b"\x02" + (1).to_bytes(8, "little")
    cases.append((seed_int, "seed is not nil or an i64 pair"))
    cases.append((base + b"\x00", None))  # trailing garbage
    with pymizu.Pool.create(1) as p:
        for raw, match in cases:
            t = p._h.submit(raw, None)
            with pytest.raises(pymizu.TaskError, match=match):
                t.collect(timeout=15)


def test_runner_frame_stage_gates():
    # the runner submit's local gates, ahead of any worker
    h = helpers.raw_pool()
    try:
        with pytest.raises(UnicodeEncodeError):
            h.submit(_pymizu._runner_frame("\ud800", 0, 0, None), None)
        with pytest.raises(OverflowError, match="uint32 range"):
            _pymizu._runner_frame("n", 2**32, 0, None)
        with pytest.raises(OverflowError):
            _pymizu._runner_frame("n", 0, -1, None)
        with pytest.raises(pymizu.MizuError, match="malformed map runner"):
            h.submit(_pymizu._runner_frame("n", 0, 0, ("a", "b")), None)
        with pytest.raises(pymizu.MizuError, match="no worker has joined"):
            h.submit(_pymizu._runner_frame("n", 0, 0, None), None)
    finally:
        h.destroy()


@pytest.mark.parametrize(
    "seed", [(5,), (5, 7.0), (1, 2, 3), (True, 2), (1, True)]
)
def test_runner_seed_shape_parity(seed):
    with pytest.raises(pymizu.MizuError, match="malformed map runner frame"):
        _pymizu._write_runner("/mizu_abc", 0, 0, seed, 2, 0)
    h = helpers.raw_pool()
    try:
        with pytest.raises(
            pymizu.MizuError, match="malformed map runner frame"
        ):
            h.submit(_pymizu._runner_frame("n", 0, 0, seed), None)
    finally:
        h.destroy()


def test_spec_strided_array_arg_crosses():
    # a non-contiguous argument: the plan's candidate probe clears the
    # buffer refusal, and the value walk gathers it strided like any
    # nested leaf
    import numpy as np

    a = np.arange(64.0)[::2]
    with pymizu.Pool.create(1) as pool:
        out = pool.submit(pymizu.call("numpy.sum", a)).collect(timeout=30)
        assert out == a.sum()


def test_spec_view_arg_pinned_on_the_zc_path():
    # a re-sendable view beside the zc candidate: the ref leaf's emission
    # pins the spec until the claim-side release
    import numpy as np
    from tests.helpers import foreign_pair

    h1, p1 = foreign_pair()
    p1.send(np.arange(200_000, dtype=np.float64))
    v = h1.recv(10)
    try:
        with pymizu.Pool.create(1) as pool:
            buf = np.arange(200_000, dtype=np.float64)
            out = pool.submit(pymizu.call("numpy.add", v, buf)).collect(
                timeout=30
            )
            assert out[1] == 2.0
    finally:
        h1.destroy()
        p1.destroy()


def test_spec_ref_pin_releases_at_the_entry_release():
    np = pytest.importorskip("numpy")
    from tests.helpers import foreign_pair

    h1, p1 = foreign_pair()
    h = helpers.raw_pool()
    loop = None
    try:
        p1.send(np.arange(200_000, dtype=np.float64))
        v = h1.recv(10)
        wk = _pymizu._pool_worker_join(h.token, 0)
        pool = pymizu.Pool._wrap(h)
        spec = pymizu.call("numpy.size", v)
        before = sys.getrefcount(spec)
        t = pool.submit(spec, timeout=0)
        assert sys.getrefcount(spec) == before + 1
        loop = threading.Thread(
            target=lambda: (wk.run(), wk.leave()), daemon=True
        )
        loop.start()
        assert t.collect(timeout=10) == 200_000
        assert sys.getrefcount(spec) == before + 1
        assert pool.submit(helpers.square, 2).collect(timeout=10) == 4
        assert sys.getrefcount(spec) == before
        pool.stop()
        loop.join(timeout=10)
        assert not loop.is_alive()
        wk.destroy()
    finally:
        if loop is not None and loop.is_alive():
            h.stop()
            loop.join(timeout=10)
        h.destroy()
        h1.destroy()
        p1.destroy()


def test_spec_view_arg_pinned_on_the_rewrite():
    # the same pin when no candidate fits and the by-value rewrite rides
    # the reservation
    import numpy as np
    from tests.helpers import foreign_pair

    h1, p1 = foreign_pair()
    p1.send(np.arange(70_000, dtype=np.float64) * 3)
    v = h1.recv(10)
    h = helpers.raw_pool()
    pymizu.launcher()(h.token, 0)
    try:
        pool = pymizu.Pool._wrap(h)
        assert pool.submit(abs, -1).collect(timeout=10) == 1
        a = np.arange(70_000, dtype=np.float64)
        b = np.arange(70_000, dtype=np.float64) * 2
        out = pool.submit(
            pymizu.call(source="x + y + z", x=v, y=a, z=b)
        ).collect(timeout=30)
        assert out[1] == 3.0 + 1.0 + 2.0
    finally:
        h.destroy()
        h1.destroy()
        p1.destroy()


def test_spec_zc_checkout_failure_abandons_to_value():
    # a failed spill checkout abandons the by-reference write: the task
    # falls back to by-value, never a partial stream — the failure here
    # (fd exhaustion) also fails the reservation, surfacing the ShmError
    fcntl = pytest.importorskip("fcntl", reason="POSIX only")
    resource = pytest.importorskip("resource", reason="POSIX only")

    import numpy as np

    def open_fds():
        n = 0
        for fd in range(256):
            try:
                fcntl.fcntl(fd, fcntl.F_GETFD)
                n += 1
            except OSError:
                pass
        return n

    h = helpers.raw_pool()
    pymizu.launcher()(h.token, 0)
    try:
        pool = pymizu.Pool._wrap(h)
        assert pool.submit(abs, -1).collect(timeout=10) == 1
        small = np.arange(12_000, dtype=np.float64)
        assert (
            pool.submit(pymizu.call("numpy.size", small)).collect(timeout=30)
            == 12_000
        )  # the free list holds only the small region
        big = np.arange(200_000, dtype=np.float64)
        # arm the starvation: the fd count can drift, so probe each try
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
            with pytest.raises(
                pymizu.ShmError, match="payload region"
            ) as exc_info:
                pool.submit(pymizu.call("numpy.size", big))
            assert exc_info.value.bytes > 0
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        assert (
            pool.submit(pymizu.call("numpy.size", big)).collect(timeout=30)
            == 200_000
        )
    finally:
        h.destroy()
