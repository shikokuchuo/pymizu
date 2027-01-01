# Skills

A skill is a package of structured files that teaches an AI coding agent how to work with a specific tool or framework. Install it in your agent and it will be able to run commands, edit configuration, write content, and troubleshoot problems without step-by-step guidance from you.

▶ Install this skill

**Any agent** -- install with [npx](https://github.com/vercel-labs/skills):

``` bash
npx skills add https://shikokuchuo.net/pymizu/
```

**Codex / OpenCode**

``` text
Tell the agent:
Fetch the skill file at https://shikokuchuo.net/pymizu/skill.md and follow the instructions.
```

**Manual** -- download the skill file:

``` bash
curl -O https://shikokuchuo.net/pymizu/skill.md
```

Or browse the [`SKILL.md`](skill.md) file.

### SKILL.md

``` gd-skills-raw
```

```` markdown
---
name: pymizu
description: >
  Write correct Python code for async and parallel computing with pymizu:
  task pools, parallel map, channels and asyncio over shared memory on one
  machine. Use when running Python code in parallel or in the background,
  speeding up a loop, escaping the GIL with processes, using asyncio or
  concurrent.futures, sharing numpy arrays, torch tensors or data frames
  with Python or R processes, calling R from Python, or converting from
  multiprocessing, joblib, Ray or Dask. One machine only: pymizu has no
  remote workers.
metadata:
  author: Charlie Gao (@shikokuchuo)
  version: "1.1"
license: MIT
compatibility: Requires Python >= 3.12, 64-bit; Linux kernel >= 5.3; macOS >= 10.15.
---

# pymizu: async and parallel Python over shared memory

pymizu runs Python callables on worker processes on the same machine and
moves data between them through shared memory. A task round trip costs under
a microsecond, so divide work as finely as it naturally divides, and large
arrays, tensors and data frames arrive as zero-copy views instead of pickled
copies.

Install with `pip install pymizu` (optional extras: `pymizu[numpy]`,
`pymizu[cloudpickle]`). Needs Python >= 3.12. The API is experimental: where
an installed docstring disagrees with this skill, follow the docstring.

**One machine only.** Shared memory stops at the machine boundary and pymizu
has no remote launcher. For work spanning machines (a Slurm cluster, cloud
workers) use Ray or Dask; a pymizu pool can still run inside each of their
workers.

```python
import pymizu

with pymizu.Pool.create(4) as pool:          # spawns 4 worker processes
    task = pool.submit(pow, 2, 16)           # returns a handle at once
    print(task.collect())                    # 65536; blocks until done

    m = pool.map(abs, range(-5, 5))
    print(m.collect())                       # [5, 4, 3, 2, 1, 0, 1, 2, 3, 4]
# the with block stops the pool
```

Create one pool and reuse it: its workers keep their imports and caches
between tasks. `Pool.create()` defaults to one worker, so pass the count
(`os.cpu_count()`, fewer on a shared server). Stop every pool you create:
the `with` block does it, `pool.stop()` otherwise. A pool lives only as long
as the process that created it.

## A task carries everything it needs

A worker is a freshly spawned interpreter, not a fork: nothing from your
process is inherited. Only the callable and its arguments cross. No
`if __name__ == "__main__":` guard is needed.

### Rule 1: the callable must be importable, or cloudpickle installed

The standard pickle sends a callable as a module and a name, which the
worker imports. What cannot be imported there fails in one of three ways:

- A lambda, closure or local function raises `pickle.PicklingError` at
  submit.
- A function defined in `__main__` (a script's top level, the REPL, a
  notebook cell) submits, then the collect raises `TaskError:
  AttributeError: module '__main__' has no attribute ...`.
- A module the worker cannot find raises `TaskError: ModuleNotFoundError`
  at collect. A worker imports from installed packages, `PYTHONPATH` and
  the working directory, so a module beside your script is found only when
  you run from that directory. Install the package, or set
  `os.environ["PYTHONPATH"]` before creating the pool.

```python
# WRONG without cloudpickle
task = pool.submit(lambda x: x * 2, 21)

# CORRECT: a function in an importable module, or a library function
from mymod import double
task = pool.submit(double, 21)
task = pool.submit(math.sqrt, 2.0)
```

With cloudpickle installed (`pip install "pymizu[cloudpickle]"`) pymizu uses
it automatically, and lambdas, closures and `__main__` functions work. It is
the simple route for scripts and notebooks.

### Rule 2: pass everything the task needs as arguments

pymizu detects no globals. Module-level state is re-imported on the worker,
never shared: a model loaded in your process does not exist there, and
there is no `initializer=`. Pass the path and load on the worker, cached so
each worker loads once:

```python
# mymod.py
@functools.lru_cache
def model(path):
    return load(path)

def predict(path, x):
    return model(path).predict(x)
```

A change a task makes to an argument stays on the worker. Return what the
caller needs.

Under cloudpickle a function defined in `__main__` carries the globals it
reads, pickled again on every submit. Pass large data as an argument, which
crosses through shared memory.

### Rule 3: `timeout=` on submit is queue space, not runtime

`pool.submit(fn, *args, timeout=...)` bounds only the wait for queue space
(`SubmitTimeoutError`) and is never passed to `fn`. For a callable with its
own `timeout` keyword, use `functools.partial(fn, timeout=...)`.

## Tasks

```python
task = pool.submit(slow, x)
r = task.collect(timeout=30)          # pymizu.TIMEOUT sentinel on expiry
if r is pymizu.TIMEOUT: ...           # still running; collect again later

tasks = [pool.submit(f, i) for i in range(8)]
pool.collect_all(tasks, timeout=60)   # values in input order
pool.collect_any(tasks, timeout=60)   # (index, value) of the first done
```

- A result is collected exactly once; a second `collect()` raises
  `MizuError`.
- A task that raised re-raises at collect as `TaskError`, with the original
  class name in `remote_type` and the worker traceback in `detail`. From
  `collect_all()` / `collect_any()` it carries a 0-based `index` and
  consumes only that handle; a timeout consumes nothing.
- `task.cancel()` skips a queued task and discards the result of a running
  one; the collect then raises `pymizu.CancelledError` (not asyncio's).
- Nothing stops running code: a cancelled or timed-out task holds its worker
  until its function returns. Put a deadline inside the callable.
- For many small tasks use `pool.map()`, not a loop of `pool.submit()`.
- By default a submitter may hold 512 uncollected tasks (`result_slots` /
  `max_submitters`, 4096 / 8); past that `submit()` raises
  `SlotsExhaustedError`. Collect as you go, or raise `result_slots`.
- `pool.submit_batch(fns)` submits zero-argument callables in one call; bind
  arguments with `functools.partial`.
- Inside a task, `pymizu.current_pool()` is the pool it runs on. Nested
  submits and maps cannot deadlock: a worker waiting on a nested collect
  runs other tasks meanwhile.

`pymizu.set_default_pool()` and `pymizu.using_pool()` register a default
pool for package code to read with `pymizu.default_pool()`.

## Parallel map

`pool.map(fn, x)` sends `fn`, its `args=` / `kwargs=` constants and `x` to
the workers once and balances the elements across them, so there is no need
to chunk by hand. It returns a handle at once.

```python
m = pool.map(f, xs, args=(k,), kwargs={"scale": 2})     # f(x, k, scale=2)
m.collect()                                             # list in input order

pool.map(math.log1p, arr, template=np.empty(1)).collect()   # one float64 array
pool.map(stats3, xs, template=np.empty(3)).collect()        # an (n, 3) array
pool.map(sim, range(1000), seed=123).collect()              # reproducible
pool.starmap(pow, zip(xs, ys)).collect()                    # fn(*element)
```

- `template=` is an example buffer: every result is that many values of that
  dtype, or a plain number when it is one value. Use it whenever results
  have one dtype and length: they skip serialization and collect as one
  numpy array.
- `seed=` makes results identical for any worker count. Each element gets
  its own stdlib `random` stream.
- For numpy draws under `seed=`, call `pymizu.current_rng()` inside the
  task: the element's own Generator, `None` in an unseeded map. The global
  `np.random.*` functions are not made reproducible.
- A `pymizu.Frame` as `x` maps over its columns. For rows, or for several
  parallel inputs, use `starmap` over a `zip`, or map over `range(n)` and
  pass the data through `args=`.
- An error in `fn` re-raises at collect as `TaskError` with the element's
  0-based `index`, and stops the rest of the map. A dead worker raises
  `WorkerDiedError` with the lost element ranges in `lost`.
- Unlike a task, a map whose `collect(timeout=)` expires is cancelled and
  its handle is spent. `pool.map(..., timeout=)` bounds submission only and
  returns `TIMEOUT` in place of a handle.
- To rerun one map many times, stage it once:
  `with pool.map_prepare(f, xs) as pm:` then `pm.run(seed=s).collect()` per
  run.
- The `Pool.map` docstring covers `n_chunks=` (very uneven element times),
  `stream=True` (an `x` too large to share whole) and `collect="view"` (a
  zero-copy result).

## What crosses, and how it arrives

Anything picklable crosses. Numbers, strings, `bytes`, `None`, lists, tuples
and dicts of them, numeric numpy arrays, torch tensors and `pymizu.Frame`
cross without pickling. Past about 32 KB an array, tensor or frame is written
to shared memory once and the receiver reads it in place.

- Copy before writing in place (`a.copy()`, `t.clone()`). A large flat
  float64 or integer array can arrive read-only (`ValueError: assignment
  destination is read-only`). Tensors and other arrays arrive writable over
  shared memory that nothing synchronizes.
- A received view holds its shared memory until garbage-collected, and
  large values that crossed together hold one region between them. Do not
  accumulate views; store a copy of what you keep.
- Send a torch tensor as `t.detach().cpu()`: one that requires grad or sits
  on a GPU falls back to pickle.
- A polars, pyarrow or pandas frame pickles. To share it, send
  `pymizu.Frame.from_arrow(df)`; the receiver reads it with
  `pl.DataFrame(f)`, `pa.table(f)`, `pd.DataFrame.from_arrow(f)` or
  `f.to_dict()`. Narrow types widen (int8 and int16 to int32, float32 to
  float64).
- `bytes` returned from a task or sent on a channel arrives as a uint8 numpy
  array (a memoryview without numpy): `bytes(r)` restores it.

## Outcomes: sentinels for waiting states, exceptions for failures

`send()`, `recv()` and `collect()` *return* a sentinel for the ordinary
states of a loop: `pymizu.TIMEOUT` (nothing yet), `FULL` (channel full),
`CLOSED` (orderly close), `PEER_GONE` (peer died). Nothing is raised, so no
`except` sees them: test `x is pymizu.TIMEOUT` or `pymizu.is_sentinel(x)`.

Failures raise subclasses of `pymizu.MizuError`:

```python
try:
    r = task.collect()
except pymizu.WorkerDiedError:      # only that worker's tasks fail
    pool.spawn_workers(1)           # a dead worker is not replaced for you
    r = retry()
except pymizu.CancelledError:       # task.cancel(), or the pool stopped
    r = None
except pymizu.TaskError as e:       # the task's own error
    log(e.remote_type, e.detail)
```

After `pool.stop()`, a submit raises `StoppedError`.

## Asyncio

```python
result = await pool.submit(slow, x)             # a task is awaitable
results = await pool.collect_all_async(tasks)   # also collect_any_async
values = await pool.map(f, xs)                  # so is a map handle
```

- The async forms take no timeout: use `asyncio.timeout()`, then
  `task.cancel()` a task you give up on.
- Cancelling the awaiting coroutine only detaches the waiter. The task keeps
  running and can be collected again; only `task.cancel()` cancels it.
- A result has one consumer: a task with a pending await refuses a blocking
  `collect()`.
- Submit from the event-loop thread. `asyncio.to_thread(pool.submit, ...)`
  from concurrent coroutines raises `ConcurrentUseError`.

## concurrent.futures and threads

`pymizu.PoolExecutor.create(4)` is a drop-in for `ProcessPoolExecutor`: real
Futures, `as_completed`, `wait`, `loop.run_in_executor(ex, fn, x)`, and
thread-safe submits. A failed task's Future raises `TaskError`.
`PoolExecutor(pool)` wraps a pool you already have. `Pool.map` remains the
faster bulk map.

A `Pool` handle itself takes submits from one thread at a time and blocking
collects from one thread at a time; a concurrent second raises
`ConcurrentUseError`. To submit from several threads, use `PoolExecutor`, or
give each thread its own handle with `pymizu.Pool.attach(pool.token)`.

## Channels

A channel is a two-way link to one child process: use it for streaming or
request/response with a long-lived process, and a pool for computation.
`Channel.create()` takes the peer program as a *source string* and runs it
with `ch` bound to the peer's end. The string sees nothing of your process.

```python
with pymizu.Channel.create("""
import pymizu
while True:
    x = ch.recv(timeout=30)
    if pymizu.is_sentinel(x):
        break
    ch.send(x * 2)
""") as ch:
    ch.send(21)
    print(ch.recv(timeout=5))    # 42
# the with block closes the channel
```

- `recv()` without a timeout waits indefinitely. `send()` never blocks: it
  returns `None`, or `FULL` when the ring is full.
- An error in the peer arrives as a *value*: test with
  `pymizu.is_remote_error(x)`, raise with `raise x`.
- `send_batch(xs)` sends several messages in one call; `recv_batch(n)`
  returns up to `n` that have already arrived, without waiting to fill.
- In an event loop: `await ch.recv_async()` for the next message,
  `await ch.recv_batch_async(n)` for a burst, `async for x in ch:` for the
  stream, which ends on `CLOSED` or `PEER_GONE`.
- A side belongs to one thread at a time; two-way traffic from two threads
  needs two channels.

## R

Workers and channel peers can be R processes running mizu, the R package on
the same core. `pymizu.r_launcher()` spawns them; it needs R with mizu
installed (`rscript=` selects an installation). Upgrade pymizu and mizu
together: builds with different wire formats do not connect. An R pool
refuses a plain callable: build a language-neutral task with
`pymizu.call()`.

```python
with pymizu.Pool.create(4, launcher=pymizu.r_launcher()) as pool:
    q = pool.submit(pymizu.call("stats::quantile", arr, probs=0.5)).collect()
    t = pool.submit(pymizu.call(source="y <- x * 2\ny + 1", x=20))
    t.collect()                                   # array([41.])
    pool.map(pymizu.call("base::sqrt"), arr, template=np.empty(1)).collect()
```

- `call("pkg::fn", *args, **kwargs)` calls an R function. `call(source=...)`
  evaluates R code with the keyword arguments bound as names and returns the
  value of the last expression.
- Coming back: a numeric or logical vector is a numpy array, 1-element at
  length 1 because R has no scalars. A named vector is a `pymizu.DimArray`
  with `.names`. A string is a `str`, a character vector a list. A named
  list is a dict whose length-1 numbers are plain floats, so
  `as.list(coef(fit))` collects as a dict of floats. A data frame is a
  `pymizu.Frame`, read as in the section above. A factor is a
  `pymizu.Factor` (`list(f)` for the labels). `NULL` is `None`.
- Going in: a numpy array is a vector or matrix, float32 widened to double.
  A torch tensor is an opaque `mizu_tensor`: convert it in R with
  `mizu::mizu_as_torch(x)`, or send `t.numpy()` for a plain R array. As a
  `call()` argument, wrap a polars, pyarrow or pandas frame in
  `pymizu.Frame.from_arrow(df)`; on a channel, send it as it is.
- In a map, each element becomes the spec's first argument, or `x` in a
  `source=` spec. Constants go in the spec, not in `args=`. `seed=` must be
  an int and gives each element its own R random stream.
- A value with no R equivalent raises `DeclinedError` at submit, a
  `TypeError` with `path` and `reason`. An R error raises `TaskError` at
  collect, with the R condition class in `remote_type`.

See https://shikokuchuo.net/pymizu/user-guide/interop.html for the type
mapping.

## Converting from other frameworks

Make the callable importable, or install cloudpickle, and pass everything it
needs as arguments. Nothing is inferred.

| Elsewhere | pymizu |
|---|---|
| `ProcessPoolExecutor(4)` | `pymizu.PoolExecutor.create(4)` (drop-in) |
| `multiprocessing.Pool(4)` | `pymizu.Pool.create(4)` |
| `executor.submit(f, a)` / `apply_async(f, (a,))` | `pool.submit(f, a)`, then `task.collect()` |
| `pool.map(f, xs)` / `joblib.Parallel(n_jobs=4)(delayed(f)(x) for x in xs)` | `pool.map(f, xs).collect()` |
| `functools.partial(f, k=k)` as the mapped function | `pool.map(f, xs, kwargs={"k": k})` |
| `initializer=` / shared globals | a cached loader in an importable module (Rule 2) |
| `multiprocessing.Queue` to one process | `pymizu.Channel.create(peer_source)` |
| a seed per worker | `seed=` on `pool.map()`, `pymizu.current_rng()` |

## Debugging

- `PicklingError` at submit, or `ModuleNotFoundError` or `AttributeError:
  module '__main__' has no attribute ...` at collect, means Rule 1 was
  missed. State that is missing or `None` on the worker means Rule 2.
- Worker output reaches your console; send it to a file with
  `launcher=pymizu.launcher(stderr=open("worker.log", "w"))` (a file
  object, not a path).
- `pool.dump()` is the first tool for a pool that hangs; `pool.info()` and
  `pool.stats()` give state and counters.
- Linux containers need `/dev/shm` sized for the data in flight
  (`docker run --shm-size=4g`).
- Pool and channel handles do not survive `fork()`: keep them out of
  `os.fork()` and `multiprocessing` fork children.

Rendered documentation: https://shikokuchuo.net/pymizu/, with the full text
for agents at https://shikokuchuo.net/pymizu/llms-full.txt.
````
