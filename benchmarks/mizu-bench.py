"""Benchmark: the pymizu channel and pool, the Python mirror of mizu's
dev/bench/mizu-bench.R (without the mirai/nanonext comparison rows).

With no arguments it prints the report: each number as it lands and a
summary table at the end. It asserts nothing about timings.

  1. sequential round-trip  const task, 1 worker: submit + collect loop
  2. pipelined throughput   const task, 1 worker: fire n, collect n;
                            channel and pool each carry a batched row
  3. payload round-trip     identity task on float64 vectors of 8 KB /
                            800 KB / 8 MB, 1 worker: data both ways.
                            Slots are sized to the payload where the 2^20
                            slot_size cap allows, so 8 KB and 800 KB ride
                            in-slot (RAWVEC) and 8 MB takes the zero-copy
                            tier (an SHM_VEC view per payload)
  4. parallel fan-out       small compute tasks, 4 workers: fire all,
                            collect all (in-process loop as the anchor)
  5. streaming              one-way const messages: channel send_batch /
                            recv_batch
  6. parallel map           Pool.map, 4 workers, mirroring mizu-bench.R's
                            section 6: the trivial-f overhead regime
                            (plain / template / seed / prepared, us/elt),
                            winsum over 2000 elements as the compute
                            regime (in-process loop as the anchor), a
                            20,000-element scaling row, a template row at
                            that size, and the skew regime (1% heavy
                            elements, us/elt)
  7b. string list staging   1M strings to an in-process foreign peer: plain
                            lists with inline and MIZS staging, and a named
                            StringVector under MIZS
  9. event-driven           asyncio over the notify endpoints: the armed
                            channel row, await-per-message and
                            await-per-task rows, one-future collections,
                            64 concurrent waiters, and the PoolExecutor
                            outstanding-count regression guard (9b)
  10. frame arguments       a region-backed Frame as a task argument: the
                            worker's by-name wrap of a wide frame
  11. frame maps            Pool.map over a Frame's columns: one-shot over a
                            copy-backed frame (the input write included) and
                            a region-backed one, and prepared; 11b compares
                            narrow, wide, mixed and string frames with a map
                            of the column list and a submit per column
  12. frame pickles         a copy-backed Frame through pickle at protocol 4:
                            dumps + loads of numeric frames, and the sends
                            that pickle one (a small frame over a channel and
                            as a task argument, a complex frame and a second
                            region-sized argument past the zero-copy floor)
  13. generic bundles       identity tasks on an N-D ndarray, DataFrame and
                            multi-array container through the generic fallback
  14. tensor arguments      one and two n-D arrays as task arguments at 4 KiB,
                            1 MiB and 64 MiB each, and the same as
                            torch.Tensors when torch is installed

Report timings are best-of-3 after warm-up; single runs on a busy machine
still jitter.

Sections 1 to 5, 7b, the trivial-f and skew rows of section 6 and sections
10 to 14 are also the managed row registry of the shared benchmark driver
(../libmizu/tools/bench.py): GROUPS below, the same workload closures the
report times. The driver reaches them through tools/bench-arm.sh, never by
this path:

  mizu-bench.py --list                  the registry, one JSON object a row
  mizu-bench.py --group <name> --json   five raw samples per row of a group
  mizu-bench.py --selftest              where pymizu was loaded from, here
                                        and in one spawned worker

A sample is a fixed number of operations, the row's `ops`, identical in
every invocation and never sized at run time. Each row takes one discarded
warm-up sample and five measured ones on time.perf_counter_ns(); the
shortest is reported as min_ms and the driver applies the floor. The other
sections stay report-only: their figures support no regression verdict.

Run the report from the repo root (the workers inherit it as their working
directory, which is what makes benchmarks.tasks importable to them):

  python benchmarks/mizu-bench.py
"""

import asyncio
import json
import os
import pickle
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REPS = 3
SAMPLES = 5
results = []

# The measured package, numpy and the task callables, bound by load(): an
# import of this file starts nothing, and --list needs none of them.
np = None
pymizu = None
const = identity = plus_one = skewed = winsum = winsum_t = None
frame_rows = frame_rows2 = col_touch = None
module_paths = total_bytes = None


def load():
    global np, pymizu, module_paths, frame_rows, frame_rows2, col_touch
    global total_bytes
    global const, identity, plus_one, skewed, winsum, winsum_t

    # OpenBLAS idles its thread pool spinning at 100% CPU, which contends
    # with the measured processes on few-core hosts (the pipelined row
    # swung 31% on a 4C/8T laptop). The suite's numpy use is array
    # plumbing, never BLAS, so one thread costs it nothing; an explicit
    # user setting wins.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, ROOT)

    import numpy
    from benchmarks import tasks

    import pymizu as package

    np = numpy
    pymizu = package
    const, identity, plus_one = tasks.const, tasks.identity, tasks.plus_one
    skewed, winsum, winsum_t = tasks.skewed, tasks.winsum, tasks.winsum_t
    frame_rows, col_touch = tasks.frame_rows, tasks.col_touch
    frame_rows2 = tasks.frame_rows2
    module_paths = tasks.module_paths
    total_bytes = tasks.total_bytes


def note(scenario, framework, value, unit):
    print(f"  {framework:<20} {value:>15,.1f} {unit}", flush=True)
    results.append((scenario, framework, value, unit))


def _timed(f):
    t0 = time.perf_counter_ns()
    f()
    return (time.perf_counter_ns() - t0) / 1e6


def best_ms(f):
    return min(_timed(f) for _ in range(REPS))


def note_us(scenario, framework, ops, f, unit="us/task"):
    note(scenario, framework, best_ms(f) * 1000 / ops, unit)


def note_rate(scenario, framework, ops, f, unit="tasks/s"):
    note(scenario, framework, ops / best_ms(f) * 1000, unit)


def warmup(f, n=200):
    for _ in range(n):
        f()


def pipeline(fire, reap, n):
    ts = [fire() for _ in range(n)]
    for t in ts:
        reap(t)


def assert_result_slot_share(pool, n):
    info = pool.info()
    assert info["result_slots"] // info["max_submitters"] >= n


def worker_launcher(token, slot):
    # cwd pins the workers' sys.path[0] to the repo root, wherever the
    # bench itself was invoked from
    return subprocess.Popen(
        [sys.executable, "-m", "pymizu.worker", token, str(slot)], cwd=ROOT
    )


def with_pool(workers, f, **args):
    p = pymizu.Pool.create(
        workers, max_submitters=2, launcher=worker_launcher, **args
    )
    try:
        f(p)
    finally:
        p.stop(timeout=15)


def with_channel(source, f, **args):
    ch = pymizu.Channel.create(source, **args)
    try:
        f(ch)
    finally:
        ch.close(timeout=10)


ECHO_PEER = """
import pymizu
while True:
    x = ch.recv()
    if x is pymizu.CLOSED or x is pymizu.PEER_GONE:
        break
    ch.send(x)
"""

BATCH_PEER = """
import pymizu
while True:
    xs = ch.recv_batch(4096)
    if xs is pymizu.CLOSED or xs is pymizu.PEER_GONE:
        break
    ch.send_batch(xs)
"""

# Rows and groups
#
# A row is one measured loop with its own setup and teardown. setup(state)
# returns (run, teardown): run() is one sample of `ops` operations, always
# the same count. A group is the rows that share a process: open() builds
# the state they share and close() releases it, and the rows run in order,
# so a row may depend on the state the rows before it left.
#
# Ids, units and directions mirror mizu's registry where the scenario does.
# A row is tagged "core", the default `ab` set, only once an A/A run on the
# primary host has passed it at 20 pairs and the previous release has the
# API it measures (dev/design/tooling.md).


class Row:
    def __init__(
        self, id, scenario, framework, unit, ops, setup, doc, tags, rate=False
    ):
        self.id = id
        self.scenario = scenario
        self.framework = framework
        self.unit = unit
        self.ops = ops
        self.setup = setup
        self.doc = doc
        self.tags = list(tags)
        self.rate = rate


class Group:
    def __init__(
        self, name, rows, open=lambda: None, close=lambda state: None
    ):
        self.name = name
        self.rows = rows
        self.open = open
        self.close = close


def channel_row(source, body, **args):
    """A row that holds one channel: body(ch) warms it and returns run."""

    def setup(state):
        ch = pymizu.Channel.create(source, **args)

        def teardown():
            ch.close(timeout=10)

        try:
            return body(ch), teardown
        except BaseException:
            teardown()
            raise

    return setup


def foreign_channel_row(cap_names, body):
    """A row over an in-process foreign pair: body(state, h, p) returns run."""

    def setup(state):
        from pymizu import _pymizu

        h = _pymizu._channel_new(1024, 1 << 16, 1 << 24, False, b"")
        try:
            caps = 0
            for name in cap_names:
                caps |= getattr(_pymizu, name)
            p, _ = _pymizu._channel_attach(
                h.token, _ident=(_pymizu.MIZU_LANG_R, caps)
            )
        except BaseException:
            h.destroy()
            raise

        def teardown():
            p.destroy()
            h.destroy()

        try:
            p.ready_set()
            assert h.ready_wait(10)
            return body(state, h, p), teardown
        except BaseException:
            teardown()
            raise

    return setup


def pool_row(workers, body, **args):
    """A row that holds one pool: body(p) warms it and returns run."""

    def setup(state):
        p = pymizu.Pool.create(
            workers, max_submitters=2, launcher=worker_launcher, **args
        )

        def teardown():
            p.stop(timeout=15)

        try:
            return body(p), teardown
        except BaseException:
            teardown()
            raise

    return setup


def report_group(group, after=None):
    """The report's reduction of a group: the best of REPS samples a row."""
    state = group.open()
    try:
        for row in group.rows:
            run, teardown = row.setup(state)
            try:
                ms = best_ms(run)
            finally:
                teardown()
            value = row.ops / ms * 1000 if row.rate else ms * 1000 / row.ops
            note(row.scenario, row.framework, value, row.unit)
            if after and row.id in after:
                after[row.id](state)
    finally:
        group.close(state)


# 1. sequential round-trip

SEQ_N = 60000  # a round trip is us-scale: run long


def seq_channel(payload):
    def body(ch):
        warmup(lambda: (ch.send(payload), ch.recv(timeout=30)))

        def run():
            for _ in range(SEQ_N):
                ch.send(payload)
                ch.recv(timeout=30)

        return run

    return channel_row(ECHO_PEER, body, capacity=1024)


def seq_pool(p):
    warmup(lambda: p.submit(const).collect(timeout=30))

    def run():
        for _ in range(SEQ_N):
            p.submit(const).collect(timeout=30)

    return run


SEQUENTIAL = Group(
    "sequential",
    [
        Row(
            "seq.channel",
            "sequential rt",
            "pymizu channel",
            "us/rt",
            SEQ_N,
            seq_channel(1),
            "send 1 to an echo peer and receive it back",
            ["core", "channel"],
        ),
        # small flat containers ride the compact codec: one fused
        # count/write walk per send is the staging cost these rows watch
        Row(
            "seq.channel_codec_list",
            "sequential rt",
            "pymizu channel (codec list)",
            "us/rt",
            SEQ_N,
            seq_channel([1, "alpha", 2.5, None, True, b"\x00\xff"]),
            "the same round trip of a six-element mixed list",
            ["core", "channel", "codec"],
        ),
        Row(
            "seq.channel_codec_dict",
            "sequential rt",
            "pymizu channel (codec dict)",
            "us/rt",
            SEQ_N,
            seq_channel({"a": 1, "b": "x", "c": 2.5, "d": None}),
            "the same round trip of a four-key dict",
            ["core", "channel", "codec"],
        ),
        Row(
            "seq.pool",
            "sequential rt",
            "pymizu pool",
            "us/task",
            SEQ_N,
            pool_row(1, seq_pool),
            "one worker, submit and collect of a constant task",
            ["core", "pool"],
        ),
    ],
)

# 2. pipelined throughput

PIPE_N = 10000
PIPE_K = 10  # cycles per sample
PIPE_KB = 40  # a batched round trip is several times cheaper


def pipe_channel(ch):
    warmup(lambda: (ch.send(1), ch.recv(timeout=30)))

    def run():
        for _ in range(PIPE_K):
            for _ in range(PIPE_N):
                ch.send(1)
            for _ in range(PIPE_N):
                ch.recv(timeout=30)

    return run


def pipe_channel_batch(ch):
    batch = [1] * 4096

    def stream(m):
        sent = 0
        while sent < m:
            want = min(4096, m - sent)
            sent += ch.send_batch(batch[:want])
        got = 0
        while got < m:
            xs = ch.recv_batch(4096, timeout=30)
            if pymizu.is_sentinel(xs):
                raise RuntimeError(
                    "pymizu channel batch: peer stopped echoing"
                )
            got += len(xs)

    warmup(lambda: stream(100))

    def run():
        for _ in range(PIPE_KB):
            stream(PIPE_N)

    return run


# a submitter's outstanding tasks are bounded by its result-slot share, so
# fire-n-then-collect needs result_slots / max_submitters >= n
def pipe_pool(p):
    assert_result_slot_share(p, PIPE_N)

    def fire():
        return p.submit(const)

    def reap(t):
        return t.collect(timeout=30)

    warmup(lambda: reap(fire()))

    def run():
        for _ in range(PIPE_K):
            pipeline(fire, reap, PIPE_N)

    return run


# the batch pair: one submit crossing + one collect crossing per burst
def pipe_pool_batch(p):
    assert_result_slot_share(p, PIPE_N)
    fns = [const] * PIPE_N
    warmup(
        lambda: p.collect_all(
            p.submit_batch(fns[:100], timeout=30), timeout=30
        )
    )

    def run():
        for _ in range(PIPE_K):
            p.collect_all(p.submit_batch(fns, timeout=30), timeout=30)

    return run


PIPELINED = Group(
    "pipelined",
    [
        Row(
            "pipe.channel",
            "pipelined",
            "pymizu channel",
            "rt/s",
            PIPE_K * PIPE_N,
            channel_row(ECHO_PEER, pipe_channel),
            "send n of 1 to an echo peer, then receive n",
            ["core", "channel"],
            rate=True,
        ),
        Row(
            "pipe.channel_batch",
            "pipelined",
            "pymizu channel batch",
            "rt/s",
            PIPE_KB * PIPE_N,
            channel_row(BATCH_PEER, pipe_channel_batch),
            "send_batch and recv_batch of 1 against a batch echo peer",
            ["core", "channel"],
            rate=True,
        ),
        Row(
            "pipe.pool",
            "pipelined",
            "pymizu pool",
            "tasks/s",
            PIPE_K * PIPE_N,
            pool_row(1, pipe_pool, result_slots=20480),
            "one worker, submit n constant tasks then collect n",
            ["core", "pool"],
            rate=True,
        ),
        Row(
            "pipe.pool_batch",
            "pipelined",
            "pymizu pool batch",
            "tasks/s",
            PIPE_K * PIPE_N,
            pool_row(1, pipe_pool_batch, result_slots=20480),
            "one worker, submit_batch and collect_all of n constant tasks",
            ["core", "pool"],
            rate=True,
        ),
    ],
)

# event-driven pool collects (probation)

ASYNC_N = 10000
ASYNC_K = 10
ASYNC_BURST = 1000


def async_pool(p):
    async def drain(n):
        for _ in range(n):
            assert (await p.submit(const).collect_async()) == 1

    asyncio.run(drain(200))
    return lambda: asyncio.run(drain(ASYNC_N))


def async_pool_many(p):
    assert_result_slot_share(p, ASYNC_BURST)

    async def bursts(k):
        for _ in range(k):
            futs = [
                p.submit(const).collect_async() for _ in range(ASYNC_BURST)
            ]
            for fut in futs:
                assert (await fut) == 1

    asyncio.run(bursts(1))
    return lambda: asyncio.run(bursts(ASYNC_K))


ASYNC = Group(
    "async",
    [
        Row(
            "async.pool",
            "event-driven",
            "pymizu collect_async",
            "us/task",
            ASYNC_N,
            pool_row(1, async_pool),
            "one worker, submit a constant task and await its future",
            ["pool"],
        ),
        Row(
            "async.pool_many",
            "event-driven",
            "pymizu collect_async, many outstanding",
            "tasks/s",
            ASYNC_K * ASYNC_BURST,
            pool_row(1, async_pool_many, result_slots=2048),
            "one worker, 1000 constant tasks with one pending future each",
            ["pool"],
            rate=True,
        ),
    ],
)

# 2a. nonblocking ready drains (probation)

READY_N = 80000
READY_CAP = 256


def ready_channel_drain(state):
    from pymizu import _pymizu

    h = _pymizu._channel_new(64, 256, 1 << 16, False, b"")
    try:
        p, _ = _pymizu._channel_attach(h.token)
    except BaseException:
        h.destroy()
        raise

    def teardown():
        p.destroy()
        h.destroy()

    try:
        p.ready_set()
        assert h.ready_wait(10)
        send = p.send
        batch = h.recv_batch
        burst = h._recv_burst
        expected = [1]

        def run():
            for _ in range(READY_N):
                if (
                    send(1) is not None
                    or batch(READY_CAP, timeout=0) != expected
                ):
                    raise RuntimeError("nonblocking batch drain failed")
                if send(1) is not None or burst(READY_CAP) != expected:
                    raise RuntimeError("nonblocking burst drain failed")

        return run, teardown
    except BaseException:
        teardown()
        raise


READY_DRAIN = Group(
    "readydrain",
    [
        Row(
            "channel.ready_drain",
            "nonblocking ready drain",
            "pymizu channel batch + burst",
            "us/recv",
            2 * READY_N,
            ready_channel_drain,
            "one ready item per receive, split evenly between zero-timeout"
            " recv_batch and the async burst verb",
            ["channel", "nonblocking"],
        )
    ],
)

# 3. payload round-trip

# (id, float64 elements, operations per sample, tags, pool arguments)
PAYLOADS = [
    ("payload.8KB", 1000, 12000, ["core"], dict(slot_size=16384)),
    (
        "payload.800KB",
        100000,
        500,
        ["core"],
        dict(
            injection_cap=16,
            per_worker_cap=16,
            result_slots=4,
            slot_size=1048576,
        ),
    ),
    ("payload.8MB", 1000000, 200, ["core"], dict()),
]


def payload_row(ident, size, n, tags, args):
    def body(p):
        x = np.random.random(size)
        assert np.array_equal(p.submit(identity, x).collect(timeout=30), x)

        def run():
            for _ in range(n):
                p.submit(identity, x).collect(timeout=30)

        return run

    return Row(
        ident,
        f"payload {8 * size:,} B",
        "pymizu pool",
        "us/task",
        n,
        pool_row(1, body, **args),
        f"one worker, identity task on a float64 vector of {8 * size:,} bytes",
        [*tags, "pool", "payload"],
    )


PAYLOAD = Group("payload", [payload_row(*payload) for payload in PAYLOADS])

# 4. parallel fan-out

FANOUT_N = 2000
FANOUT_K = 5  # bursts per sample


def fanout_pool(p):
    assert_result_slot_share(p, FANOUT_N)

    def fire():
        return p.submit(winsum, 0)

    def reap(t):
        return t.collect(timeout=30)

    pipeline(fire, reap, FANOUT_N)

    def run():
        for _ in range(FANOUT_K):
            pipeline(fire, reap, FANOUT_N)

    return run


FANOUT = Group(
    "fanout",
    [
        Row(
            "fanout.pool",
            "fan-out",
            "pymizu pool",
            "tasks/s",
            FANOUT_K * FANOUT_N,
            pool_row(4, fanout_pool),
            "four workers, submit n winsum tasks then collect n",
            ["core", "pool"],
            rate=True,
        ),
    ],
)

# 5. streaming

STREAM_N = 200000
STREAM_BATCH = 4096
STREAM_K = 10  # rounds per sample

# the peer counts arrivals and sends one receipt per n, so the same channel
# serves the warm-up round and every sample
STREAM_PEER = f"""
import pymizu
total = 0
while True:
    xs = ch.recv_batch({STREAM_BATCH})
    if xs is pymizu.CLOSED or xs is pymizu.PEER_GONE:
        break
    total += len(xs)
    if total >= {STREAM_N}:
        ch.send(total)
        total = 0
"""


def stream_channel(ch):
    batch = [1] * STREAM_BATCH

    def stream_round():
        sent = 0
        while sent < STREAM_N:
            want = min(STREAM_BATCH, STREAM_N - sent)
            sent += ch.send_batch(batch[:want])
        if ch.recv(timeout=60) != STREAM_N:
            raise RuntimeError("stream count mismatch")

    stream_round()

    def run():
        for _ in range(STREAM_K):
            stream_round()

    return run


STREAMING = Group(
    "streaming",
    [
        Row(
            "stream.channel",
            "streaming",
            "pymizu channel",
            "msg/s",
            STREAM_K * STREAM_N,
            channel_row(STREAM_PEER, stream_channel),
            "one-way send_batch of 1, one receipt per n messages",
            ["core", "channel"],
            rate=True,
        ),
    ],
)

# 7b. string list staging

STRING_LIST_N = 1000000
STRING_LIST_K = 10


def string_list_case(cap_names):
    def body(xs, h, p):
        def run():
            for _ in range(STRING_LIST_K):
                h.send(xs)
                p.recv(timeout=60)

        warmup(run, n=1)
        return run

    return foreign_channel_row(cap_names, body)


def plain_strings():
    return [f"str-{i:08d}" for i in range(STRING_LIST_N)]


def named_strings():
    xs = pymizu.StringVector(f"str-{i:08d}" for i in range(STRING_LIST_N))
    xs.names = tuple(f"name-{i:08d}" for i in range(STRING_LIST_N))
    return xs


STRING_LIST = Group(
    "stringlist",
    [
        Row(
            "stringlist.channel.inline",
            "stage str list 0x0b",
            "pymizu channel (foreign)",
            "us/send",
            STRING_LIST_K,
            string_list_case(()),
            "send a plain 1M-element list[str] inline to a foreign peer",
            ["channel", "payload"],
        ),
        Row(
            "stringlist.channel.mizs",
            "stage str list MIZS",
            "pymizu channel (foreign)",
            "us/send",
            STRING_LIST_K,
            string_list_case(("MIZU_CAP_MIZS",)),
            "send a plain 1M-element list[str] through MIZS to a foreign peer",
            ["channel", "payload"],
        ),
    ],
    open=plain_strings,
)

# Separate probation: an older base declines the StringVector at group setup.
NAMED_STRING = Group(
    "stringnamed",
    [
        Row(
            "stringnamed.channel.mizs",
            "stage named str MIZS",
            "pymizu channel (foreign)",
            "us/send",
            STRING_LIST_K,
            string_list_case(
                ("MIZU_CAP_MIZS", "MIZU_CAP_ATTRS", "MIZU_CAP_LABELED_STR")
            ),
            "send a named 1M-element StringVector through MIZS to a foreign"
            " peer",
            ["channel", "payload", "labeled"],
        ),
    ],
    open=named_strings,
)

# 6. parallel map

# overhead regime: trivial f, where per-element cost is the whole story
MAP_N = 10000
MAP_K = 80  # map calls per sample: a trivial map is sub-ms, so loop
MAP_K_SEED = 2  # a seeded map derives one stream per element: far slower


def map_row(ident, framework, body, doc, k=MAP_K):
    def setup(state):
        return body(*state)

    return Row(
        ident,
        "map trivial f",
        framework,
        "us/elt",
        k * MAP_N,
        setup,
        doc,
        ["core", "map"],
    )


def map_plain(p, xs):
    p.map(plus_one, xs).collect()  # warm-up

    def run():
        for _ in range(MAP_K):
            p.map(plus_one, xs).collect()

    return run, lambda: None


def map_template(p, xs):
    tmpl = np.empty(1)

    def run():
        for _ in range(MAP_K):
            p.map(plus_one, xs, template=tmpl).collect()

    return run, lambda: None


# deterministic per-element streams: the price of reproducibility
def map_seed(p, xs):
    def run():
        for _ in range(MAP_K_SEED):
            p.map(plus_one, xs, seed=42).collect()

    return run, lambda: None


# streaming: x crosses to workers in window slices, one chunk task each —
# the per-element cost of the chunk's local-index loop
def map_stream(p, xs):
    def run():
        for _ in range(MAP_K):
            p.map(plus_one, xs, stream=True).collect()

    return run, lambda: None


# prepared: stage once, run many — per-run cost is submit + collect, and
# back-to-back runs hit the workers' cached map contexts
def map_prepared(p, xs):
    pm = p.map_prepare(plus_one, xs)
    try:
        pm.run().collect()  # warm-up
    except BaseException:
        pm.close()
        raise

    def run():
        for _ in range(MAP_K):
            pm.run().collect()

    return run, pm.close


SPEC_STREAM_K = 16


def map_spec_stream_prepared(state):
    p, _ = state
    fn = pymizu.call("builtins.abs")
    x = np.arange(2048, dtype=np.float64)
    try:
        pm = p.map_prepare(fn, x, stream=True, n_chunks=256)
    except TypeError as e:
        if "cannot stream" not in str(e):
            raise
        pm = None
    if pm is None:
        p.map(fn, x, stream=True, n_chunks=256).collect()

        def run():
            for _ in range(SPEC_STREAM_K):
                p.map(fn, x, stream=True, n_chunks=256).collect()

        return run, lambda: None
    pm.run().collect()

    def run():
        for _ in range(SPEC_STREAM_K):
            pm.run().collect()

    return run, pm.close


def map_open():
    p = pymizu.Pool.create(4, max_submitters=2, launcher=worker_launcher)
    return p, np.arange(MAP_N, dtype=np.float64)


def map_close(state):
    state[0].stop(timeout=15)


# The rows share one four-worker pool and run in this order: back-to-back
# maps hit the workers' cached map contexts, which is part of the measure.
MAP = Group(
    "map",
    [
        map_row(
            "map.plain",
            "pymizu pool",
            map_plain,
            "four workers, Pool.map of v + 1 over n float64 elements",
        ),
        map_row(
            "map.template",
            "pymizu template",
            map_template,
            "the same map with a one-element float64 template",
        ),
        map_row(
            "map.seed",
            "pymizu seed",
            map_seed,
            "the same map with seed=42",
            MAP_K_SEED,
        ),
        map_row(
            "map.stream",
            "pymizu stream",
            map_stream,
            "the same map with stream=True",
        ),
        map_row(
            "map.prepared",
            "pymizu prepared",
            map_prepared,
            "run() of the same map prepared once",
        ),
    ],
    open=map_open,
    close=map_close,
)

MAP_SKEW_N = 4000
MAP_SKEW_K = 4


def map_skew(p):
    xs = list(range(MAP_SKEW_N))

    def collect():
        m = p.map(skewed, xs)
        assert m.kind == "region"
        m.collect(timeout=30)

    collect()

    def run():
        for _ in range(MAP_SKEW_K):
            collect()

    return run


MAP_SPEC_STREAM = Group(
    "mapspecstream",
    [
        Row(
            "map.spec_stream_prepared",
            "map spec stream 256",
            "pymizu prepared / one-shot",
            "us/map",
            SPEC_STREAM_K,
            map_spec_stream_prepared,
            "four workers, repeated raw-x spec streams; prepared when "
            "supported, one-shot on older bases",
            ["map", "spec", "stream"],
        )
    ],
    open=map_open,
    close=map_close,
)

MAP_SKEW = Group(
    "mapskew",
    [
        Row(
            "map.skew",
            "map skewed f",
            "pymizu pool",
            "us/elt",
            MAP_SKEW_K * MAP_SKEW_N,
            pool_row(4, map_skew),
            "four workers, 1% heavy elements clustered at the head",
            ["map"],
        )
    ],
)

# 6a. native descriptor-carried ndarray maps (probation)


def native_map_collect(p, fn, x, kind):
    m = p.map(fn, x)
    assert m.kind == kind
    m.collect(timeout=30)


def native_map_case(dtype, shape, kind, k):
    def setup(p):
        x = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
        fn = plus_one if len(shape) == 1 else np.sum
        native_map_collect(p, fn, x, kind)

        def run():
            for _ in range(k):
                native_map_collect(p, fn, x, kind)

        return run, lambda: None

    return setup


def native_prepared_case(dtype, shape, k):
    def setup(p):
        x = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
        replacement = x + 1
        fn = plus_one if len(shape) == 1 else np.sum
        pm = p.map_prepare(fn, x)
        try:
            m = pm.run(x=replacement)
            assert m.kind == "region"
            m.collect(timeout=30)
        except BaseException:
            pm.close()
            raise

        def run():
            for _ in range(k):
                m = pm.run(x=replacement)
                assert m.kind == "region"
                m.collect(timeout=30)

        return run, pm.close

    return setup


def native_map_row(ident, dtype, shape, kind, k, doc, prepared=False):
    setup = (
        native_prepared_case(dtype, shape, k)
        if prepared
        else native_map_case(dtype, shape, kind, k)
    )
    return Row(
        ident,
        "map native ndarray",
        "pymizu prepared" if prepared else f"pymizu {kind}",
        "us/elt",
        k * shape[0],
        setup,
        doc,
        ["map", "native"],
    )


NATIVE_MAP = Group(
    "mapnative",
    [
        native_map_row(
            "mapnative.f32.blob",
            "float32",
            (256,),
            "blob",
            200,
            "four workers, Pool.map of v + 1 over 256 float32 elements",
        ),
        native_map_row(
            "mapnative.f32.region",
            "float32",
            (100000,),
            "region",
            2,
            "four workers, Pool.map of v + 1 over 100,000 float32 elements",
        ),
        native_map_row(
            "mapnative.nd.blob",
            "float64",
            (64, 4),
            "blob",
            250,
            "four workers, Pool.map of numpy.sum over 64 four-element rows",
        ),
        native_map_row(
            "mapnative.nd.region",
            "float64",
            (2000, 1000),
            "region",
            5,
            "four workers, Pool.map of numpy.sum over 2,000 1,000-element "
            "rows",
        ),
        native_map_row(
            "mapnative.f32.prepared",
            "float32",
            (100000,),
            "region",
            2,
            "four workers, prepared replacement over 100,000 float32 elements",
            True,
        ),
        native_map_row(
            "mapnative.nd.prepared",
            "float64",
            (2000, 1000),
            "region",
            5,
            "four workers, prepared replacement over 2,000 1,000-element rows",
            True,
        ),
    ],
    open=lambda: pymizu.Pool.create(
        4, max_submitters=2, slot_size=65536, launcher=worker_launcher
    ),
    close=lambda p: p.stop(timeout=15),
)


# 10. frames as task arguments

FRAME_WIDE_COLS = 8192
FRAME_WIDE_N = 80  # tasks per sample: the wrap is the cost, so loop


def numeric_frame(ncols, nrow):
    """A copy-backed float64 Frame built without an Arrow producer (the
    bench arms install numpy only)."""
    from pymizu._pymizu import _frame_rebuild

    col = ("g", [0.5 * k for k in range(nrow)])
    return _frame_rebuild([f"c{i}" for i in range(ncols)], [col] * ncols, None)


def region_frame(p, frame):
    """The frame as a worker's result: region-backed past the zero-copy
    floor, so a later task argument crosses by name."""
    return p.submit(identity, frame).collect(timeout=60)


def frame_byname_wide(p):
    # 8,192 columns of 40 rows: 2.5 MiB of data, past the zero-copy floor
    f = region_frame(p, numeric_frame(FRAME_WIDE_COLS, 40))
    nrow = len(f)
    assert p.submit(frame_rows, f).collect(timeout=60) == nrow  # warm-up

    def run():
        for _ in range(FRAME_WIDE_N):
            p.submit(frame_rows, f).collect(timeout=60)

    return run


# Probation: no row here is core until it has passed its A/A run.
FRAME = Group(
    "frame",
    [
        Row(
            "frame.byname.wide",
            "frame argument",
            "pymizu by name, wide",
            "us/task",
            FRAME_WIDE_N,
            pool_row(1, frame_byname_wide),
            "one worker, submit + collect of a task whose argument is a"
            " region-backed Frame of 8,192 float64 columns",
            ["frame", "pool"],
        ),
    ],
)

FRAME_MAP_COLS = 64
FRAME_MAP_ROWS = (4 << 20) // (FRAME_MAP_COLS * 8)
FRAME_MAP_K_COPY = 48
FRAME_MAP_K_REGION = 240
FRAME_MAP_K_PREPARED = 480


def frame_map_row(ident, framework, body, doc, k):
    def setup(state):
        return body(*state)

    return Row(
        ident,
        "frame map 4 MiB",
        framework,
        "us/map",
        k,
        setup,
        doc,
        ["frame", "map"],
    )


def frame_map_copy(p, f, rb):
    def run():
        for _ in range(FRAME_MAP_K_COPY):
            p.map(col_touch, f).collect()

    return run, lambda: None


def frame_map_region(p, f, rb):
    def run():
        for _ in range(FRAME_MAP_K_REGION):
            p.map(col_touch, rb).collect()

    return run, lambda: None


def frame_map_prepared(p, f, rb):
    pm = p.map_prepare(col_touch, f)
    try:
        pm.run().collect()  # warm-up
    except BaseException:
        pm.close()
        raise

    def run():
        for _ in range(FRAME_MAP_K_PREPARED):
            pm.run().collect()

    return run, pm.close


def frame_map_open():
    p = pymizu.Pool.create(4, max_submitters=2, launcher=worker_launcher)
    try:
        f = numeric_frame(FRAME_MAP_COLS, FRAME_MAP_ROWS)
        return p, f, region_frame(p, f)
    except BaseException:
        p.stop(timeout=15)
        raise


def frame_map_close(state):
    state[0].stop(timeout=15)


# Separate probation keeps unsupported older releases from voiding frame rows.
FRAME_MAP = Group(
    "framemap",
    [
        frame_map_row(
            "framemap.copy",
            "pymizu copy-backed",
            frame_map_copy,
            "four workers, Pool.map of a column sum over a copy-backed"
            " Frame of 64 float64 columns, the input region write included",
            FRAME_MAP_K_COPY,
        ),
        frame_map_row(
            "framemap.region",
            "pymizu region-backed",
            frame_map_region,
            "the same map over the Frame as received in shared memory",
            FRAME_MAP_K_REGION,
        ),
        frame_map_row(
            "framemap.prepared",
            "pymizu prepared",
            frame_map_prepared,
            "run() of the same map prepared once over the copy-backed Frame",
            FRAME_MAP_K_PREPARED,
        ),
    ],
    open=frame_map_open,
    close=frame_map_close,
)

# 12. frame pickles: a copy-backed Frame through pickle at protocol 4

PICKLE_ROWS = 4096
# Operations per sample, sized on the packed state. The list state these
# rows are compared with costs up to 400 times as much an operation, so the
# counts sit near the floor to keep the slower arm of an `ab` to seconds.
PICKLE_K_SMALL = 8000
PICKLE_K_FLOOR = 3000
PICKLE_K_LARGE = 3
PICKLE_K_UINT64 = 500
PICKLE_K_ADOPTED = 640
PICKLE_K_MIXED = 500
PICKLE_K_STRING = 500
PICKLE_K_FACTOR = 500
PICKLE_K_FACTOR_HIGH = 100
SEND_K_CHANNEL = 800
SEND_K_TASK = 2000
SEND_K_COMPLEX = 24
SEND_K_TWO = 50
SEND_K_MAP = 1000


def list_frame(columns):
    """A copy-backed Frame from list-state columns, the state every version
    reads."""
    from pymizu._pymizu import _frame_rebuild

    names = [f"c{i}" for i in range(len(columns))]
    return _frame_rebuild(names, columns, None)


def with_nulls(values):
    return [None if k % 5 == 1 else v for k, v in enumerate(values)]


def uint64_frame():
    col = ("L", with_nulls([2**63 + k for k in range(PICKLE_ROWS)]))
    return list_frame([col] * 8)


def adopted_frame():
    """Columns that borrow an Arrow producer's buffers, nulls in the
    validity bitmap only."""
    n = PICKLE_ROWS
    source = list_frame(
        [
            ("g", with_nulls([0.5 * k for k in range(n)])),
            ("i", with_nulls(list(range(n)))),
            ("l", with_nulls([k << 32 for k in range(n)])),
            ("L", with_nulls([2**63 + k for k in range(n)])),
        ]
        * 2
    )
    return pymizu.Frame.from_arrow(source)


def mixed_numeric_frame():
    n = PICKLE_ROWS
    return list_frame(
        [
            ("b", with_nulls([k % 3 == 0 for k in range(n)])),
            (
                "t",
                with_nulls([1700000000000000 + k for k in range(n)]),
                "UTC",
                "u",
            ),
            ("Z", with_nulls([complex(k, -k) for k in range(n)])),
            ("C", [k % 256 for k in range(n)]),
        ]
        * 2
    )


def pickle_string_frame(ncols, nrow, nulls=False):
    values = [f"value-{k}-水" for k in range(257)]
    col = ("s", [values[k % len(values)] for k in range(nrow)])
    if nulls:
        col = ("s", with_nulls(col[1]))
    return list_frame([col] * ncols)


def small_string_frame():
    col = ("s", ["xx" if k & 1 else "yy" for k in range(500)])
    return list_frame([col] * 8)


def factor_frame(ncols, nrow, nlev):
    levels = [f"level-{k}-水" for k in range(nlev)]
    col = ("d", [k % nlev for k in range(nrow)], levels)
    return list_frame([col] * ncols)


def region_string_frame():
    from pymizu import _pymizu

    frame = _pymizu._frame_input(pickle_string_frame(8, PICKLE_ROWS), 0)
    assert _pymizu._frame_debug(frame)["region"] is not None
    return frame


def pickle_mixed_frame():
    n = PICKLE_ROWS
    strings = pickle_string_frame(1, n, nulls=True).__reduce__()[1][1][0]
    factors = factor_frame(1, n, 31).__reduce__()[1][1][0]
    columns = [
        ("b", with_nulls([k % 3 == 0 for k in range(n)])),
        (
            "t",
            with_nulls([1700000000000000 + k for k in range(n)]),
            "UTC",
            "u",
        ),
        strings,
        factors,
        ("Z", with_nulls([complex(k, -k) for k in range(n)])),
        ("C", [k % 256 for k in range(n)]),
    ]
    return list_frame(columns * 2)


def complex_frame(ncols, nrow):
    col = ("Z", [complex(k, 0.5) for k in range(nrow)])
    return list_frame([col] * ncols)


def pickle_row(ident, framework, build, ops, doc):
    def setup(state):
        f = build()

        def run():
            for _ in range(ops):
                pickle.loads(pickle.dumps(f, protocol=4))

        return run, lambda: None

    return Row(
        ident,
        "frame pickle",
        framework,
        "us/rt",
        ops,
        setup,
        doc,
        ["frame", "pickle"],
    )


# Probation. A round trip is dumps + loads in this process.
PICKLE_SPECS = [
    (
        "framepickle.numeric.small",
        "4 x 50 float64",
        lambda: numeric_frame(4, 50),
        PICKLE_K_SMALL,
        "pickle dumps + loads of a copy-backed Frame of 4 float64"
        " columns of 50 rows",
    ),
    (
        "framepickle.numeric.floor",
        "8 x 500 float64",
        lambda: numeric_frame(8, 500),
        PICKLE_K_FLOOR,
        "the same round trip of 8 float64 columns of 500 rows, 32 KB,"
        " just below the zero-copy floor",
    ),
    (
        "framepickle.numeric.large",
        "64 x 131,072 float64",
        lambda: numeric_frame(64, 131072),
        PICKLE_K_LARGE,
        "the same round trip of 64 float64 columns of 131,072 rows, 64 MiB",
    ),
    (
        "framepickle.uint64.nulls",
        "8 x 4,096 uint64, nulls",
        uint64_frame,
        PICKLE_K_UINT64,
        "the same round trip of 8 uint64 columns of 4,096 rows, one"
        " value in five null",
    ),
    (
        "framepickle.adopted.nulls",
        "8 x 4,096 adopted, nulls",
        adopted_frame,
        PICKLE_K_ADOPTED,
        "the same round trip of a Frame.from_arrow() frame of float64,"
        " int32, int64 and uint64 columns with bitmap nulls",
    ),
    (
        "framepickle.mixed",
        "8 x 4,096 mixed",
        mixed_numeric_frame,
        PICKLE_K_MIXED,
        "the same round trip of logical, timestamp, complex and raw columns",
    ),
    (
        "framepickle.string.small",
        "8 x 500 strings",
        lambda: pickle_string_frame(8, 500),
        PICKLE_K_SMALL,
        "the same round trip of 8 string columns of 500 rows",
    ),
    (
        "framepickle.string.large",
        "16 x 200,000 strings",
        lambda: pickle_string_frame(16, 200000),
        PICKLE_K_LARGE,
        "the same round trip of 16 string columns of 200,000 rows",
    ),
    (
        "framepickle.string.nulls",
        "8 x 4,096 strings, nulls",
        lambda: pickle_string_frame(8, PICKLE_ROWS, nulls=True),
        PICKLE_K_STRING,
        "the same round trip of 8 string columns of 4,096 rows, one value"
        " in five null",
    ),
    (
        "framepickle.string.region",
        "8 x 4,096 region strings",
        region_string_frame,
        PICKLE_K_STRING,
        "the same round trip of a region-backed Frame of 8 string columns"
        " of 4,096 rows",
    ),
    (
        "framepickle.factor.low",
        "8 x 4,096 factors, 7 levels",
        lambda: factor_frame(8, PICKLE_ROWS, 7),
        PICKLE_K_FACTOR,
        "the same round trip of 8 low-cardinality factor columns of"
        " 4,096 rows",
    ),
    (
        "framepickle.factor.high",
        "8 x 4,096 factors, 2,048 levels",
        lambda: factor_frame(8, PICKLE_ROWS, 2048),
        PICKLE_K_FACTOR_HIGH,
        "the same round trip of 8 high-cardinality factor columns of"
        " 4,096 rows",
    ),
    (
        "framepickle.mixed.all",
        "12 x 4,096 mixed",
        pickle_mixed_frame,
        PICKLE_K_MIXED,
        "the same round trip of logical, timestamp, string, factor, complex"
        " and raw columns",
    ),
]
FRAME_PICKLE = Group(
    "framepickle", [pickle_row(*spec) for spec in PICKLE_SPECS]
)


def pickled_channel(build, ops):
    def body(ch):
        f = build()
        warmup(lambda: (ch.send(f), ch.recv(timeout=30)), n=20)

        def run():
            for _ in range(ops):
                ch.send(f)
                ch.recv(timeout=30)

        return run

    return channel_row(ECHO_PEER, body, capacity=1024)


def pickled_nested_channel(build, ops):
    def body(ch):
        value = (build(),)
        warmup(lambda: (ch.send(value), ch.recv(timeout=30)), n=20)

        def run():
            for _ in range(ops):
                ch.send(value)
                ch.recv(timeout=30)

        return run

    return channel_row(ECHO_PEER, body, capacity=1024)


def pickled_task(build, ops, **args):
    def body(p):
        frames = build()
        nrow = sum(len(f) for f in frames)
        task = frame_rows if len(frames) == 1 else frame_rows2
        assert p.submit(task, *frames).collect(timeout=60) == nrow

        def run():
            for _ in range(ops):
                p.submit(task, *frames).collect(timeout=60)

        return run

    return pool_row(1, body, **args)


def bundle_task(build, ops):
    def body(p):
        value = build()
        p.submit(identity, value).collect(timeout=60)
        warmup(lambda: p.submit(identity, value).collect(timeout=60), n=2)

        def run():
            for _ in range(ops):
                p.submit(identity, value).collect(timeout=60)

        return run

    return pool_row(1, body)


def bundle_dataframe():
    import pandas as pd

    return pd.DataFrame({f"c{i}": np.random.random(100000) for i in range(10)})


BUNDLE_K = 64
BUNDLE = Group(
    "bundle",
    [
        Row(
            "bundle.ndarray",
            "generic fallback, 8 MB N-D ndarray",
            "pymizu pool",
            "us/task",
            BUNDLE_K,
            bundle_task(
                lambda: np.arange(1000000, dtype=np.float64).reshape(
                    1000, 1000
                ),
                BUNDLE_K,
            ),
            "one worker, identity task on an 8 MB two-dimensional float64"
            " array",
            ["pool", "payload", "pickle"],
        ),
        Row(
            "bundle.dataframe",
            "generic fallback, 8 MB DataFrame",
            "pymizu pool",
            "us/task",
            BUNDLE_K,
            bundle_task(bundle_dataframe, BUNDLE_K),
            "one worker, identity task on a pandas DataFrame of 10 float64"
            " columns",
            ["pool", "payload", "pickle"],
        ),
        Row(
            "bundle.arrays",
            "generic fallback, four arrays",
            "pymizu pool",
            "us/task",
            BUNDLE_K,
            bundle_task(
                lambda: [
                    np.arange(100000, dtype=np.float64) for _ in range(4)
                ],
                BUNDLE_K,
            ),
            "one worker, identity task on a list of four 800 KB float64"
            " arrays",
            ["pool", "payload", "pickle"],
        ),
    ],
)


def pickled_frame_map(build, ops):
    def body(p):
        frame = build()
        p.map(col_touch, frame).collect()

        def run():
            for _ in range(ops):
                p.map(col_touch, frame).collect()

        return run

    return pool_row(1, body)


def send_row(ident, framework, unit, ops, setup, doc, tags):
    return Row(ident, "frame send", framework, unit, ops, setup, doc, tags)


# Probation. Every row sends a Frame that takes the pickle path.
FRAME_SEND = Group(
    "framesend",
    [
        send_row(
            "framesend.channel.floor",
            "channel, 8 x 500",
            "us/rt",
            SEND_K_CHANNEL,
            pickled_channel(lambda: numeric_frame(8, 500), SEND_K_CHANNEL),
            "send a copy-backed Frame of 8 float64 columns of 500 rows to an"
            " echo peer and receive it back",
            ["frame", "pickle", "channel"],
        ),
        send_row(
            "framesend.task.floor",
            "task argument, 8 x 500",
            "us/task",
            SEND_K_TASK,
            pickled_task(lambda: [numeric_frame(8, 500)], SEND_K_TASK),
            "one worker, submit + collect of a task whose argument is the"
            " same Frame",
            ["frame", "pickle", "pool"],
        ),
        send_row(
            "framesend.task.complex",
            "task argument, complex",
            "us/task",
            SEND_K_COMPLEX,
            pickled_task(lambda: [complex_frame(8, 32768)], SEND_K_COMPLEX),
            "the same task over a Frame of 8 complex columns of 32,768 rows,"
            " 4 MiB: past the zero-copy floor, but a complex column has no"
            " Arrow type",
            ["frame", "pickle", "pool"],
        ),
        send_row(
            "framesend.task.two",
            "two region-sized arguments",
            "us/task",
            SEND_K_TWO,
            pickled_task(
                lambda: [numeric_frame(8, 32768), numeric_frame(8, 32768)],
                SEND_K_TWO,
            ),
            "a task of two Frame arguments of 8 float64 columns of 32,768"
            " rows, 2 MiB each: the second moves the argument tuple to pickle",
            ["frame", "pickle", "pool"],
        ),
        send_row(
            "framesend.channel.string",
            "channel, 8 x 500 strings",
            "us/rt",
            SEND_K_CHANNEL,
            pickled_nested_channel(small_string_frame, SEND_K_CHANNEL),
            "send a nested below-floor copy-backed Frame of 8 string columns"
            " of 500 rows to an echo peer and receive it back",
            ["frame", "pickle", "channel"],
        ),
        send_row(
            "framesend.task.string",
            "task argument, 8 x 500 strings",
            "us/task",
            SEND_K_TASK,
            pickled_task(lambda: [small_string_frame()], SEND_K_TASK),
            "one worker, submit + collect of a task whose argument is the"
            " same below-floor string Frame",
            ["frame", "pickle", "pool"],
        ),
        send_row(
            "framesend.map.string",
            "descriptor-carried map, 8 x 500 strings",
            "us/map",
            SEND_K_MAP,
            pickled_frame_map(small_string_frame, SEND_K_MAP),
            "one worker, Pool.map over a below-floor string Frame carried in"
            " the pickled descriptor",
            ["frame", "pickle", "map"],
        ),
    ],
)


def tensor_task(build, nargs, ops):
    def body(p):
        args = [build() for _ in range(nargs)]
        want = sum(int(x.nbytes) for x in args)
        assert p.submit(total_bytes, *args).collect(timeout=60) == want
        warmup(lambda: p.submit(total_bytes, *args).collect(timeout=60), n=2)

        def run():
            for _ in range(ops):
                p.submit(total_bytes, *args).collect(timeout=60)

        return run

    return pool_row(1, body)


def tensor_rows(prefix, framework, build):
    rows = []
    for label, nbytes, ops in (
        ("4k", 4 << 10, 16384),
        ("1m", 1 << 20, 2048),
        ("64m", 64 << 20, 32),
    ):
        for nargs in (1, 2):
            rows.append(
                Row(
                    f"{prefix}.submit{nargs}.{label}",
                    f"tensor argument x {nargs}, {label}",
                    framework,
                    "us/task",
                    ops,
                    tensor_task(
                        lambda nbytes=nbytes: build(nbytes), nargs, ops
                    ),
                    f"one worker, a task reading {nargs} float32 argument(s)"
                    f" of {nbytes} bytes each",
                    ["pool", "payload", "tensor"],
                )
            )
    return rows


def numpy_matrix(nbytes):
    return np.zeros((2, nbytes // 8), dtype=np.float32)


def torch_matrix(nbytes):
    import torch

    return torch.zeros((2, nbytes // 8), dtype=torch.float32)


# torch is optional in a benchmark arm: without it the torch group's rows
# are `na`, in their own group so the numpy rows still compare.
TENSOR = Group("tensor", tensor_rows("tensor", "pymizu pool", numpy_matrix))
TENSOR_TORCH = Group(
    "tensortorch", tensor_rows("tensortorch", "pymizu pool", torch_matrix)
)

GROUPS = [
    SEQUENTIAL,
    PIPELINED,
    ASYNC,
    READY_DRAIN,
    PAYLOAD,
    FANOUT,
    STREAMING,
    STRING_LIST,
    NAMED_STRING,
    MAP,
    MAP_SPEC_STREAM,
    MAP_SKEW,
    NATIVE_MAP,
    FRAME,
    FRAME_MAP,
    FRAME_PICKLE,
    FRAME_SEND,
    BUNDLE,
    TENSOR,
    TENSOR_TORCH,
]


# clean-collect overhead, on the map group's pool once its rows have
# reported: tiny prepared re-runs and many-chunk specs. Report-only.
def map_extras(state):
    p, _ = state
    pm32 = p.map_prepare(plus_one, list(range(32)))
    try:
        pm32.run().collect()
        note(
            "map clean collect",
            "pymizu prepared32",
            best_ms(lambda: pm32.run().collect()),
            "ms wall",
        )
    finally:
        pm32.close()
    spec_x = list(range(2048))

    def spec_stream():
        p.map(
            pymizu.call("builtins.abs"),
            spec_x,
            stream=True,
            n_chunks=256,
        ).collect()

    spec_stream()
    note(
        "map clean collect",
        "pymizu spec stream 256",
        best_ms(spec_stream),
        "ms wall",
    )

    def spec_template():
        p.map(
            pymizu.call("builtins.abs"),
            spec_x,
            template=np.empty(1),
            stream=True,
            n_chunks=256,
        ).collect()

    spec_template()
    note(
        "map clean collect",
        "pymizu spec stream 256 template",
        best_ms(spec_template),
        "ms wall",
    )

    def spec_source():
        p.map(
            pymizu.call(source="x + 1"),
            spec_x,
            stream=True,
            n_chunks=256,
        ).collect()

    spec_source()
    note(
        "map spec stream 256",
        "pymizu source",
        best_ms(spec_source),
        "ms wall",
    )

    def spec_source_prefix():
        p.map(
            pymizu.call(source="y = x + 1\ny * 2"),
            spec_x,
            stream=True,
            n_chunks=256,
        ).collect()

    spec_source_prefix()
    note(
        "map spec stream 256",
        "pymizu source prefix",
        best_ms(spec_source_prefix),
        "ms wall",
    )

    pm1 = p.map_prepare(plus_one, list(range(32)), n_chunks=1)
    try:
        pm1.run().collect()
        note(
            "map single morsel",
            "pymizu prepared32",
            best_ms(lambda: pm1.run().collect()),
            "ms wall",
        )
    finally:
        pm1.close()


# The registered sections of the report


def report_registered():
    print("\n== 1. sequential round-trip (const task, 1 worker) ==")
    report_group(SEQUENTIAL)

    print("\n== 2. pipelined throughput (const task, 1 worker) ==")
    report_group(PIPELINED)

    print("\n== 3. payload round-trip (identity task on a float64 vector) ==")
    report_group(PAYLOAD)

    print("\n== 4. parallel fan-out (winsum x 2000, 4 workers) ==")
    n = FANOUT_N
    note_rate(
        "fan-out", "in-process", n, lambda: [winsum(i) for i in range(n)]
    )
    report_group(FANOUT)

    print("\n== 5. streaming (one-way const messages, batched) ==")
    report_group(STREAMING)

    print("\n== 6. parallel map (f over n elements, 4 workers) ==")
    xs = np.arange(MAP_N, dtype=np.float64)
    note_us(
        "map trivial f",
        "in-process",
        MAP_K * MAP_N,
        lambda: [[plus_one(v) for v in xs] for _ in range(MAP_K)],
        "us/elt",
    )
    report_group(MAP, after={"map.prepared": map_extras})
    report_group(MAP_SPEC_STREAM)
    report_group(MAP_SKEW)

    report_string_list()

    print("\n== 10. frames as task arguments ==")
    report_group(FRAME)

    print("\n== 11. frame maps (column sum over 64 x 8,192, 4 workers) ==")
    report_group(FRAME_MAP)

    print("\n== 12. frame pickles (dumps + loads, protocol 4) ==")
    report_group(FRAME_PICKLE)
    for _, framework, build, *_ in PICKLE_SPECS:
        size = len(pickle.dumps(build(), protocol=4))
        note("frame pickle size", framework, size, "bytes")
    report_group(FRAME_SEND)

    print("\n== 13. generic fallback bundles (identity tasks) ==")
    report_group(BUNDLE)

    print("\n== 14. tensor arguments (n-D float32, 1 worker) ==")
    report_group(TENSOR)
    try:
        import torch  # noqa: F401
    except ImportError:
        print("  (torch not installed: the torch rows are skipped)")
    else:
        report_group(TENSOR_TORCH)


# The report-only sections


def report_map_compute():
    # compute regime: scenario 4's fan-out work as a single map call — the
    # per-element overhead above amortized against real tasks
    print("\n== 6a. map compute (Pool.map winsum x 2000, 4 workers) ==")
    n = 2000

    note_rate("map", "in-process", n, lambda: [winsum(i) for i in range(n)])

    def map_pool(p):
        xs = list(range(n))
        p.map(winsum, xs).collect()  # warm-up
        note_rate("map", "pymizu pool", n, lambda: p.map(winsum, xs).collect())

    with_pool(4, map_pool)


def report_map_scaling():
    # 6b. map scaling

    print("\n== 6b. map scaling (Pool.map winsum x 20000, 4 workers) ==")
    n = 20000

    note_rate(
        "map 20k", "in-process", n, lambda: [winsum(i) for i in range(n)]
    )

    def map_pool_20k(p):
        xs = list(range(n))
        p.map(winsum, xs).collect()  # warm-up
        note_rate(
            "map 20k", "pymizu pool", n, lambda: p.map(winsum, xs).collect()
        )

    with_pool(4, map_pool_20k)

    # 6c. template map

    print(
        "\n== 6c. template map (winsum x 20000 -> n x 2 float64, 4 workers) =="
    )

    def map_template(p):
        xs = list(range(n))
        tmpl = np.empty(2)
        p.map(winsum_t, xs, template=tmpl).collect()  # warm-up
        note_rate(
            "map template",
            "pymizu copy",
            n,
            lambda: p.map(winsum_t, xs, template=tmpl).collect(),
        )
        note_rate(
            "map template",
            "pymizu view",
            n,
            lambda: p.map(
                winsum_t, xs, template=tmpl, collect="view"
            ).collect(),
        )

    with_pool(4, map_template)


def report_conversion():
    # 7. conversion staging (the numpy / Arrow conversion pass)

    print("\n== 7. conversion staging (8 MB one-way sends, channel) ==")

    # one-way sends against an acking sink: the measured cost is the send-side
    # stage (the sink's read of a view-tier payload is a cheap wrap)
    SINK_PEER = """
import pymizu
while True:
    x = ch.recv()
    if x is pymizu.CLOSED or x is pymizu.PEER_GONE:
        break
    ch.send(True)
"""

    def arrow_masked(arr, ptype):
        """An all-valid-bitmap Arrow array with null_count "unknown" (-1): the
        masked conversion loop's fast-path shape. pyarrow computes the count
        eagerly on export, so patch each exported struct back to -1."""
        import ctypes

        import pyarrow as pa

        class ArrowArray(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_int64),
                ("null_count", ctypes.c_int64),
                ("offset", ctypes.c_int64),
                ("n_buffers", ctypes.c_int64),
                ("n_children", ctypes.c_int64),
                ("buffers", ctypes.c_void_p),
                ("children", ctypes.c_void_p),
                ("dictionary", ctypes.c_void_p),
                ("release", ctypes.c_void_p),
                ("private_data", ctypes.c_void_p),
            ]

        lib = ctypes.pythonapi
        lib.PyCapsule_GetPointer.restype = ctypes.c_void_p
        lib.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        mask = pa.py_buffer(b"\xff" * ((len(arr) + 7) // 8))
        data = pa.py_buffer(arr.tobytes())
        a = pa.Array.from_buffers(ptype, len(arr), [mask, data], null_count=-1)

        class Producer:
            def __arrow_c_array__(self):
                caps = a.__arrow_c_array__()
                ap = lib.PyCapsule_GetPointer(caps[1], b"arrow_array")
                ArrowArray.from_address(ap).null_count = -1
                return caps

        return Producer()

    try:
        import pyarrow as pa

        size = 1000000  # 8 MB as float64/int64
        n = 30

        def convert_channel(ch):
            base = np.arange(size, dtype=np.float64)
            cases = [
                ("stage memcpy", base.tobytes()),
                ("stage identity", base),
                ("stage int64", base.astype(np.int64)),
            ]
            for label, x in cases:

                def rep(x=x):
                    for _ in range(n):
                        ch.send(x)
                        ch.recv(timeout=30)

                warmup(rep, n=3)
                note_us(label, "pymizu channel", n, rep, "us/send")

        with_channel(SINK_PEER, convert_channel)
    except ImportError:
        print("  pyarrow not installed: skipped")

    # the conversion rows are foreign-only (same-language channels pickle):
    # an in-process foreign pair stands in for an R peer
    def convert_foreign():
        from pymizu import _pymizu

        size = 1000000
        n = 30
        h = _pymizu._channel_new(1024, 1 << 16, 1 << 24, False, b"")
        p, _ = _pymizu._channel_attach(
            h.token, _ident=(_pymizu.MIZU_LANG_R, 0)
        )
        p.ready_set()
        assert h.ready_wait(10)
        try:
            base = np.arange(size, dtype=np.float64)
            cases = [
                ("stage widen", base.astype(np.uint64)),
                ("stage masked", arrow_masked(base, pa.float64())),
                (
                    "stage masked int64",
                    arrow_masked(base.astype(np.int64), pa.int64()),
                ),
                (
                    "stage masked+scan",
                    arrow_masked(base.astype(np.int32), pa.int32()),
                ),
            ]
            for label, x in cases:

                def rep(x=x):
                    for _ in range(n):
                        h.send(x)
                        p.recv(timeout=30)

                warmup(rep, n=3)
                note_us(label, "pymizu channel (foreign)", n, rep, "us/send")
        finally:
            p.destroy()
            h.destroy()

    try:
        import pyarrow as pa

        convert_foreign()
    except ImportError:
        pass

    # codec staging: a nested container tree rides the compact codec whole
    print("\n== codec staging (nested tree sends, channel) ==")

    NESTED_TREE = {
        f"k{i}": [i, 2.5, "x" * 8, (True, None, b"yz")] for i in range(64)
    }

    def codec_channel(ch):
        n = 1000

        def rep():
            for _ in range(n):
                ch.send(NESTED_TREE)
                ch.recv(timeout=30)

        warmup(rep, n=3)
        note_us("stage nested tree", "pymizu channel", n, rep, "us/send")

    with_channel(SINK_PEER, codec_channel)


def report_task_args():
    # 7. task args by reference

    print("\n== 7. task args by reference: 8 MB float64 arg to a pool task ==")

    try:
        launcher = pymizu.r_launcher()
    except pymizu.MizuError:
        print("  Rscript with mizu not available: skipped")
    else:
        size = 1000000  # 8 MB as float64
        n = 24
        x = np.random.random(size)

        # same-language flat check: the private task frames are untouched
        def same_pool(p):
            assert p.submit(np.mean, x).collect(timeout=60) == float(x.mean())

            def rep():
                for _ in range(n):
                    p.submit(np.mean, x).collect(timeout=60)

            warmup(rep, n=2)
            note_us("arg 8 MB", "Python pool (flat)", n, rep, "us/task")

        with_pool(2, same_pool)

        # a fresh array stages one SHM_VEC layout write
        with pymizu.Pool.create(2, launcher=launcher) as rp:
            assert np.isclose(
                rp.submit(pymizu.call("base::mean", x)).collect(timeout=60),
                float(x.mean()),
            )

            def rep_zc():
                for _ in range(n):
                    rp.submit(pymizu.call("base::mean", x)).collect(timeout=60)

            warmup(rep_zc, n=2)
            note_us("arg 8 MB", "R pool (SHM_VEC)", n, rep_zc, "us/task")

            # a received view re-sent: REF — zero payload bytes for the
            # argument
            view = rp.submit(pymizu.call("base::identity", x)).collect(
                timeout=60
            )
            assert np.isclose(
                rp.submit(pymizu.call("base::mean", view)).collect(timeout=60),
                float(x.mean()),
            )

            def rep_ref():
                for _ in range(n):
                    rp.submit(pymizu.call("base::mean", view)).collect(
                        timeout=60
                    )

            warmup(rep_ref, n=2)
            note_us("arg 8 MB", "R pool (REF)", n, rep_ref, "us/task")

        # the submit plan walks once. The by-value filler keeps the
        # whole argument tree on the walk, so the plan's walk count is the
        # measured term (k = 0 is the no-candidate baseline)
        with pymizu.Pool.create(2, launcher=launcher) as rp:
            cands = [np.random.random(5120) for _ in range(16)]  # 40 KB each
            filler = [float(i) for i in range(3000)]
            for k in (0, 1, 4, 16):
                spec_args = (filler, *cands[:k])

                def rep_k(spec_args=spec_args):
                    for _ in range(n):
                        rp.submit(
                            pymizu.call(None, *spec_args, source="0L")
                        ).collect(timeout=60)

                warmup(rep_k, n=1)
                note_us(f"plan k = {k:2d}", "R pool", n, rep_k, "us/task")


def report_string_list():
    print("\n== 7b. string list staging: 1M strings to a foreign peer ==")
    report_group(STRING_LIST)
    report_group(NAMED_STRING)


def report_matrix():
    # 7c. f64 matrix staging

    print(
        "\n== 7c. f64 matrix staging: 8 MB F-order matrix to a foreign peer =="
    )

    # one builder, two rows: the in-process foreign pair (strlist_foreign's
    # pattern). The pair is the calibration: both paths are one bulk memcpy +
    # one region, so expect ~parity — a materially slower MIZH row means the
    # tier is doing per-element work
    def mizh_foreign():
        from pymizu import _pymizu

        a = np.arange(1024 * 1024, dtype=np.float64).reshape(
            (1024, 1024), order="F"
        )
        n = 10
        for label, ident in [
            ("stage f64 matrix 0x0f", (_pymizu.MIZU_LANG_R, 0)),
            (
                "stage f64 matrix MIZH",
                (_pymizu.MIZU_LANG_R, _pymizu.MIZU_CAP_ATTRS),
            ),
        ]:
            h = _pymizu._channel_new(1024, 1 << 16, 1 << 24, False, b"")
            p, _ = _pymizu._channel_attach(h.token, _ident=ident)
            p.ready_set()
            assert h.ready_wait(10)
            try:

                def rep(h=h, p=p):
                    for _ in range(n):
                        h.send(a)
                        p.recv(timeout=60)

                warmup(rep, n=1)
                note_us(label, "pymizu channel (foreign)", n, rep, "us/send")
            finally:
                p.destroy()
                h.destroy()

    mizh_foreign()

    # the round trip through an R echo peer — the relation of record: the
    # MIZH row carries R's view wrap at receive and the REF return, the 0x0f
    # row the attr-tag copy parsed and copied again at R's receive. A real R
    # peer always advertises ATTRS, so the 0x0f row sends the C-order twin:
    # the wire shape is the attr-tag copy either way, its per-element
    # gather standing in for the bulk convert (the before row reads
    # slightly slow)
    R_MAT_ECHO_BENCH = r"""
repeat {
  x <- mizu::mizu_recv(ch, timeout = 120)
  if (mizu::mizu_is_sentinel(x)) break
  mizu::mizu_send(ch, x)
}
"""

    try:
        mat_launcher = pymizu.r_launcher()
    except pymizu.MizuError:
        print("  Rscript with mizu not available: skipped")
    else:
        a = np.arange(1024 * 1024, dtype=np.float64).reshape(
            (1024, 1024), order="F"
        )
        a_c = np.ascontiguousarray(a)
        n = 10
        ch = pymizu.Channel.create(R_MAT_ECHO_BENCH, launcher=mat_launcher)
        try:

            def rep_ix():
                for _ in range(n):
                    ch.send(a_c)
                    ch.recv(timeout=120)

            warmup(rep_ix, n=1)
            note_us("echo f64 matrix 0x0f", "R echo", n, rep_ix, "us/rt")

            def rep_mizh():
                for _ in range(n):
                    ch.send(a)
                    ch.recv(timeout=120)

            warmup(rep_mizh, n=1)
            note_us("echo f64 matrix MIZH", "R echo", n, rep_mizh, "us/rt")
        finally:
            ch.close(timeout=10)


def report_frame_relay():
    # 8. frame relay: the per-column REF

    print("\n== 8. frame relay: 10-col 1e6-row frame, R -> polars -> R ==")

    try:
        import polars as pl
    except ImportError:
        pl = None
    try:
        frame_launcher = pymizu.r_launcher()
    except pymizu.MizuError:
        frame_launcher = None

    if pl is None or frame_launcher is None:
        print("  polars or Rscript with mizu not available: skipped")
    else:
        n = 24
        nrows = 1000000
        # the return hop, ack'd per relay: unmodified is the whole-frame REF
        # (zero payload bytes, the regression guard); one computed column is
        # 1 layout leaf + 9 remote leaves
        R_FRAME_RELAY_BENCH = r"""
df <- as.data.frame(matrix(runif(10 * 1000000), nrow = 1000000))
mizu::mizu_send(ch, df)
while (TRUE) {
  y <- mizu::mizu_recv(ch, timeout = 120)
  if (mizu::mizu_is_sentinel(y)) break
  mizu::mizu_send(ch, nrow(y))
}
"""
        ch = pymizu.Channel.create(
            R_FRAME_RELAY_BENCH, launcher=frame_launcher
        )
        try:
            f = ch.recv(120)
            df = pl.DataFrame(f)
            mod = df.with_columns((pl.col("V10") * 2).alias("V10"))

            def rep_unmod():
                for _ in range(n):
                    ch.send(df)
                    assert ch.recv(timeout=120) == nrows

            warmup(rep_unmod, n=2)
            note_us(
                "frame 10col relay",
                "R (unmodified REF)",
                n,
                rep_unmod,
                "us/rt",
            )

            def rep_mod():
                for _ in range(n):
                    ch.send(mod)
                    assert ch.recv(timeout=120) == nrows

            warmup(rep_mod, n=2)
            note_us(
                "frame 10col relay",
                "R (one computed col)",
                n,
                rep_mod,
                "us/rt",
            )

            # the same shape with one column swapped to strings (mixed <=12B
            # and >12B): polars re-views it as string_view — verified
            # read-only against the export record, the round trip REFs
            R_FRAME_STR_RELAY_BENCH = r"""
df <- as.data.frame(matrix(runif(9 * 1000000), nrow = 1000000))
df$s <- ifelse(seq_len(1000000) %% 3 == 0,
               sprintf("long-string-value-%d", seq_len(1000000)),
               sprintf("s%d", seq_len(1000000)))
mizu::mizu_send(ch, df)
while (TRUE) {
  y <- mizu::mizu_recv(ch, timeout = 120)
  if (mizu::mizu_is_sentinel(y)) break
  mizu::mizu_send(ch, nrow(y))
}
"""
            ch_str = pymizu.Channel.create(
                R_FRAME_STR_RELAY_BENCH, launcher=frame_launcher
            )
            try:
                f_str = ch_str.recv(120)
                df_str = pl.DataFrame(f_str)

                def rep_str_unmod():
                    for _ in range(n):
                        ch_str.send(df_str)
                        assert ch_str.recv(timeout=120) == nrows

                warmup(rep_str_unmod, n=2)
                note_us(
                    "frame strcol relay",
                    "R (unmodified string REF)",
                    n,
                    rep_str_unmod,
                    "us/rt",
                )
            finally:
                ch_str.close(timeout=10)

            # same-language flat check: the MIZL frame write carries no
            # remote leaves on same-language handles. A pickle-rebuilt frame
            # is heap-backed, so the REF fast path cannot fire (ahead of the
            # close — f's region unlinks with the channel)
            import pickle

            f2 = pickle.loads(pickle.dumps(f))
            from pymizu import _pymizu

            h = _pymizu._channel_new(1024, 1 << 16, 1 << 24, False, b"")
            p, _ = _pymizu._channel_attach(h.token)
            p.ready_set()
            assert h.ready_wait(10)
            try:

                def rep_same():
                    for _ in range(n):
                        h.send(f2)
                        p.recv(timeout=30)

                warmup(rep_same, n=2)
                note_us(
                    "frame 10col relay",
                    "Python (flat)",
                    n,
                    rep_same,
                    "us/send",
                )
            finally:
                p.destroy()
                h.destroy()
        finally:
            ch.close(timeout=10)


def report_frame_resend():
    # 8b. frame resend: the cached stage construction

    print("\n== 8b. frame resend (same-language, 1-col 800 KB frame) ==")

    try:
        import pyarrow as pa
    except ImportError:
        pa = None

    if pa is None:
        print("  pyarrow not available: skipped")
    else:
        from pymizu import _pymizu

        n = 60
        tbl = pa.table(
            {
                "x": pa.array(
                    [k * 0.5 for k in range(100000)], type=pa.float64()
                )
            }
        )
        h = _pymizu._channel_new(1024, 1 << 16, 1 << 24, False, b"")
        p, _ = _pymizu._channel_attach(h.token)
        p.ready_set()
        assert h.ready_wait(10)
        try:
            f0 = pymizu.Frame.from_arrow(tbl)  # heap-backed

            def rep_heap():
                for _ in range(n):
                    h.send(f0)
                    p.recv(timeout=30)

            warmup(rep_heap, n=2)
            note_us("frame resend", "heap-backed", n, rep_heap, "us/send")

            h.send(f0)
            f1 = p.recv(
                30
            )  # region-backed: the borrow skips a mapping per send

            def rep_region():
                for _ in range(n):
                    h.send(f1)
                    p.recv(timeout=30)

            warmup(rep_region, n=2)
            note_us("frame resend", "region-backed", n, rep_region, "us/send")
        finally:
            p.destroy()
            h.destroy()

    # 8c. view Arrow re-export: the clean-verdict memo

    print("\n== 8c. view Arrow re-export (validity memo) ==")

    if pa is None:
        print("  pyarrow not available: skipped")
    else:
        from pymizu import _pymizu

        m = 400

        def mapview_reexport(p):
            out = p.map(
                identity,
                range(1000000),
                template=np.empty(1, dtype=np.int64),
                collect="view",
            ).collect()

            def rep():
                for _ in range(m):
                    pa.array(out.base)

            warmup(rep, n=1)
            note_us(
                "view arrow export", "map int64 clean", m, rep, "us/export"
            )

        with_pool(1, mapview_reexport)

        # the _ShmView half over a {0, 0} region (the conversion tier's):
        # uint64 crosses as a converted f64 copy with no validity stamp
        h = _pymizu._channel_new(64, 1024, 1 << 16, False, b"")
        p, _ = _pymizu._channel_attach(
            h.token, _ident=(_pymizu.MIZU_LANG_R, 0)
        )
        p.ready_set()
        assert h.ready_wait(10)
        try:
            h.send(np.arange(1000000, dtype=np.uint64))
            v = p.recv(30).base  # the _ShmView under the numpy wrap

            def rep():
                for _ in range(m):
                    pa.array(v)

            warmup(rep, n=1)
            note_us(
                "view arrow export",
                "f64 clean (converted)",
                m,
                rep,
                "us/export",
            )
        finally:
            p.destroy()
            h.destroy()


def report_event_driven():
    # 9. event-driven consumers (asyncio, notify endpoints)

    print("\n== 9. event-driven consumers (asyncio) ==")

    n = 10000
    k = 10  # bursts per rep

    def armed_channel(ch):
        # a recv future pending the whole run: the producer pays one endpoint
        # signal total (the first publish clears the edge-triggered bit); the
        # rate must sit in the band of the unarmed pipelined row
        async def rep():
            fut = ch.recv_async()
            for _ in range(k):
                for _ in range(n):
                    ch.send(1)
                    ch.recv(timeout=30)
            ch.send(1)
            assert (await fut) == 1  # settles via the wake, disarming the rep

        warmup(lambda: (ch.send(1), ch.recv(timeout=30)))
        note_rate(
            "event-driven",
            "channel armed",
            k * n,
            lambda: asyncio.run(rep()),
            "rt/s",
        )

    with_channel(ECHO_PEER, armed_channel, capacity=1024)

    def recv_async_channel(ch):
        # one awaited future per message: the per-item async cost (enroll,
        # drain, resolve) against the sync pipelined row's anchor
        batch = [1] * 4096

        async def drain(m):
            for _ in range(m):
                assert (await ch.recv_async()) == 1

        async def rep():
            for _ in range(k):
                sent = 0
                while sent < n:
                    want = min(4096, n - sent)
                    sent += ch.send_batch(batch[:want])
                await drain(n)

        async def warm():
            sent = 0
            while sent < 100:
                sent += ch.send_batch(batch[:100])
            await drain(100)

        asyncio.run(warm())
        note_rate(
            "event-driven",
            "channel recv_async",
            k * n,
            lambda: asyncio.run(rep()),
            "rt/s",
        )

    with_channel(BATCH_PEER, recv_async_channel)

    def cancel_async_channel(ch):
        # cancelled waiters behind a live head: the detach cost alone —
        # tail-first cancels are the deque removal's O(fifo) case, making
        # the rep quadratic in the tail
        w = 1000
        c = 5  # reps per measurement: cancels total c * w

        async def rep():
            for _ in range(c):
                head = ch.recv_async()
                futs = [ch.recv_async() for _ in range(w)]
                for f in reversed(futs):
                    f.cancel()
                ch.send(1)
                assert (await head) == 1
                # the cancelled tail is reclaimed by the next drains

        asyncio.run(rep())  # warm-up
        note_rate(
            "event-driven",
            "channel recv_async cancel",
            c * w,
            lambda: asyncio.run(rep()),
            "cancel/s",
        )

    with_channel(ECHO_PEER, cancel_async_channel, capacity=1024)

    def collect_async_pool(p):
        # one enrollment per task: the per-enroll/settle cost the collection
        # forms below amortize
        assert_result_slot_share(p, n)

        async def warm():
            for t in [p.submit(const) for _ in range(200)]:
                await t.collect_async()

        async def rep():
            ts = [p.submit(const) for _ in range(n)]
            for t in ts:
                await t.collect_async()

        asyncio.run(warm())
        note_rate(
            "event-driven", "pool collect_async", n, lambda: asyncio.run(rep())
        )

    with_pool(1, collect_async_pool, result_slots=20480)

    def collect_all_async_pool(p):
        # one future per collection: the async counterpart of the pool batch
        # row
        assert_result_slot_share(p, n)
        fns = [const] * n

        async def warm():
            await p.collect_all_async(p.submit_batch(fns[:100], timeout=30))

        async def rep():
            for _ in range(k):
                await p.collect_all_async(p.submit_batch(fns, timeout=30))

        asyncio.run(warm())
        note_rate(
            "event-driven",
            "pool collect_all_async",
            k * n,
            lambda: asyncio.run(rep()),
        )

    with_pool(1, collect_all_async_pool, result_slots=20480)

    def many_waiters_pool(p):
        # w concurrent collections: every wake scans every enrolled waiter on
        # the submitter's one coalescing word
        w, t = 64, 156
        assert_result_slot_share(p, w * t)
        fns = [const] * t

        async def rep():
            cols = [
                p.collect_all_async(p.submit_batch(fns, timeout=30))
                for _ in range(w)
            ]
            await asyncio.gather(*cols)

        asyncio.run(rep())
        note_rate(
            "event-driven",
            "pool 64 waiters",
            w * t,
            lambda: asyncio.run(rep()),
        )

    with_pool(1, many_waiters_pool, result_slots=20480)


def report_executor():
    print("\n== 9b. executor (PoolExecutor, 4 workers) ==")

    def executor_rows():
        # the regression-guard harness: trivial tasks fanned out m at a time,
        # awaited via wrap_future + gather — per-submit re-checks and per-pass
        # scans grow with the outstanding count
        with pymizu.PoolExecutor.create(
            4, max_submitters=2, result_slots=16384, launcher=worker_launcher
        ) as ex:
            for m in (500, 1000, 2000, 4000):
                assert_result_slot_share(ex._pool, m)

                async def rep(m=m):
                    futs = [
                        asyncio.wrap_future(ex.submit(winsum, 0))
                        for _ in range(m)
                    ]
                    await asyncio.gather(*futs)

                asyncio.run(rep())
                note_rate(
                    "executor outstanding",
                    f"{m:>5}",
                    m,
                    lambda: asyncio.run(rep()),
                )

    executor_rows()

    def executor_sync_row():
        # the adapter's own overhead apart from the asyncio wrap (whose
        # per-future self-pipe write is a stdlib floor): submit m, then
        # result() m — the futures are long done by the reap loop
        with pymizu.PoolExecutor.create(
            4, max_submitters=2, result_slots=16384, launcher=worker_launcher
        ) as ex:
            assert_result_slot_share(ex._pool, 1000)

            def rep():
                futs = [ex.submit(const) for _ in range(1000)]
                for f in futs:
                    assert f.result() == 1

            rep()
            note_us("executor sync", "Python", 1000, rep)

    executor_sync_row()


def mixed_frame(ncols, nrow):
    """A copy-backed Frame cycling float64, int32, string and factor
    columns, built without an Arrow producer."""
    from pymizu._pymizu import _frame_rebuild

    kinds = [
        ("g", [0.5 * k for k in range(nrow)]),
        ("i", list(range(nrow))),
        ("s", [f"value-{k % 1000}" for k in range(nrow)]),
        ("d", [k % 3 for k in range(nrow)], ["u", "v", "w"]),
    ]
    return _frame_rebuild(
        [f"c{i}" for i in range(ncols)],
        [kinds[i % len(kinds)] for i in range(ncols)],
        None,
    )


def string_frame(ncols, nrow):
    from pymizu._pymizu import _frame_rebuild

    col = ("s", [f"string value {k}" for k in range(nrow)])
    return _frame_rebuild([f"c{i}" for i in range(ncols)], [col] * ncols, None)


def frame_map_shape(p, label, f, n):
    """One shape's rows: n maps a sample, reported per map."""
    print(f"  -- {label}")
    rb = region_frame(p, f)
    cols = list(f.to_dict().values())

    def rep_list():
        for _ in range(n):
            p.map(col_touch, cols).collect()

    # Bound batches so wide frames cannot exhaust the submitter's result slots.
    def rep_submit():
        for _ in range(n):
            for lo in range(0, len(cols), 256):
                ts = [p.submit(col_touch, c) for c in cols[lo : lo + 256]]
                for t in ts:
                    t.collect()

    def rep_copy():
        for _ in range(n):
            p.map(col_touch, f).collect()

    def rep_region():
        for _ in range(n):
            p.map(col_touch, rb).collect()

    pm = p.map_prepare(col_touch, f)

    def rep_prepared():
        for _ in range(n):
            pm.run().collect()

    try:
        for framework, rep in [
            ("map of the column list", rep_list),
            ("submit per column", rep_submit),
            ("frame map, copy-backed", rep_copy),
            ("frame map, region-backed", rep_region),
            ("frame map, prepared", rep_prepared),
        ]:
            warmup(rep, n=1)
            note(label, framework, best_ms(rep) / n, "ms/map")
    finally:
        pm.close()


def report_frame_map():
    print("\n== 11b. frame maps: one map of a column touch, 4 workers ==")

    def body(p):
        frame_map_shape(
            p, "narrow 64x131072 f64", numeric_frame(64, 131072), 3
        )
        frame_map_shape(p, "wide 2048x1024 f64", numeric_frame(2048, 1024), 3)
        frame_map_shape(p, "very wide 8192x64 f64", numeric_frame(8192, 64), 3)
        frame_map_shape(p, "mixed 64x32768", mixed_frame(64, 32768), 3)
        frame_map_shape(p, "strings 16x200000", string_frame(16, 200000), 2)

    with_pool(4, body)


REPORT_ONLY = [
    report_map_compute,
    report_map_scaling,
    report_conversion,
    report_task_args,
    report_matrix,
    report_frame_relay,
    report_frame_resend,
    report_frame_map,
    report_event_driven,
    report_executor,
]


def report():
    load()
    print(
        f"pymizu {pymizu.__version__} | core {pymizu._core_version} | "
        f"Python {sys.version.split()[0]} | {sys.platform} "
        f"{os.uname().machine}"
    )
    report_registered()
    for section in REPORT_ONLY:
        section()
    print("\n== summary ==")
    seen = list(dict.fromkeys(scenario for scenario, *_ in results))
    for s in seen:
        for scenario, framework, value, unit in results:
            if scenario == s:
                print(
                    f"  {scenario:<20} {framework:<20} {value:>15,.1f} {unit}"
                )


# The managed runner


def emit(obj):
    print(json.dumps(obj), flush=True)


def list_rows():
    for group in GROUPS:
        for row in group.rows:
            emit(
                {
                    "id": row.id,
                    "group": group.name,
                    "unit": row.unit,
                    "better": "higher" if row.rate else "lower",
                    "tags": row.tags,
                    "doc": row.doc,
                }
            )


def sample_row(row, state):
    """One discarded warm-up sample, then SAMPLES measured ones in ns."""
    run, teardown = row.setup(state)
    try:
        run()
        elapsed = []
        for _ in range(SAMPLES):
            t0 = time.perf_counter_ns()
            run()
            elapsed.append(time.perf_counter_ns() - t0)
        return elapsed
    finally:
        teardown()


def reason(exc):
    return " ".join(f"{type(exc).__name__}: {exc}".split()) or "failed"


def measure_group(name):
    """Every row of one group, in registry order. A row that fails emits
    `na` and the group carries on; so does a group whose open() fails."""
    group = next((g for g in GROUPS if g.name == name), None)
    if group is None:
        print(f"unknown group: {name}", file=sys.stderr)
        return 2
    load()
    try:
        state = group.open()
    except Exception as exc:
        for row in group.rows:
            emit(
                {
                    "row": row.id,
                    "unit": row.unit,
                    "na": f"group setup failed: {reason(exc)}",
                }
            )
        return 0
    try:
        for row in group.rows:
            try:
                elapsed = sample_row(row, state)
            except Exception as exc:
                emit({"row": row.id, "unit": row.unit, "na": reason(exc)})
                continue
            if min(elapsed) <= 0:
                emit(
                    {
                        "row": row.id,
                        "unit": row.unit,
                        "na": "the clock returned a non-positive sample",
                    }
                )
                continue
            if row.rate:
                samples = [row.ops * 1e9 / ns for ns in elapsed]
            else:
                samples = [ns / 1e3 / row.ops for ns in elapsed]
            emit(
                {
                    "row": row.id,
                    "unit": row.unit,
                    "samples": samples,
                    "min_ms": min(elapsed) / 1e6,
                }
            )
    finally:
        group.close(state)
    return 0


def selftest():
    """Where the package and its extension were loaded from, in this
    process and in one spawned worker, and the installed version."""
    from importlib import metadata

    load()
    here = module_paths()

    def in_worker(p):
        emit(
            {
                "paths": here + p.submit(module_paths).collect(timeout=60),
                "version": metadata.version("pymizu"),
            }
        )

    with_pool(1, in_worker)
    return 0


def main(argv):
    if not argv:
        report()
        return 0
    if argv == ["--list"]:
        list_rows()
        return 0
    if argv == ["--selftest"]:
        return selftest()
    if len(argv) == 3 and argv[0] == "--group" and argv[2] == "--json":
        return measure_group(argv[1])
    print(
        "usage: mizu-bench.py [--list | --group <name> --json | --selftest]",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
