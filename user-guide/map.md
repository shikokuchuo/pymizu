# Parallel map

`Pool.map(fn, x)` maps `fn` over `x` on the pool and returns a [Map](../reference/Map.md#pymizu.Map) handle immediately: setup and submission happen at the call, and you collect results from the handle. A map is not a loop over `pool.submit()`: the function, its constant `args=`/`kwargs=`, and the data are written to shared memory once, and one *runner* task per worker divides up the elements:

``` python
import pymizu

with pymizu.Pool.create(4) as pool:
    result = pool.map(abs, range(-5, 5)).collect()

result
```

    [5, 4, 3, 2, 1, 0, 1, 2, 3, 4]

## The `Map` handle

A map collects exactly once, through the handle:

- `handle.collect(timeout=None)` blocks for the results: a list in input order, or with `template=` the gathered output area (a view with `collect="view"`). On `timeout` expiry the outstanding work is cancelled and you get the `TIMEOUT` sentinel, not an exception.
- `handle.collect_async()`, or `await handle`, resolves one `asyncio.Future` with the same results when they arrive, with no blocking or polling. Cancelling the Future only detaches the waiter: the handle can be collected blocking again, and the map is never cancelled. A streaming map (`stream=True`) can only be collected blocking, because its sliding task window advances in the blocking collect loop.
- `handle.cancel()` stops the run: workers halt within about one batch, and a pending collect, blocking or async, ends with [CancelledError](../reference/CancelledError.md#pymizu.CancelledError).

[Pool.map()](../reference/pymizu.Pool.map.md)'s own `timeout=` bounds submission only: on its expiry the tasks already in are cancelled and [Pool.map()](../reference/pymizu.Pool.map.md) itself returns the `TIMEOUT` sentinel (no handle). A dropped uncollected handle cancels at garbage collection, so no work is wasted.

## Scheduling

Each runner claims batches of elements from a shared counter, and the batch size adapts: a cheap `fn` runs in large batches at near-zero scheduling cost, while an expensive or uneven one takes smaller batches to keep workers balanced. `n_chunks=` sets the batch size directly.

A 1-D C-contiguous numpy array of float64, int32, int64, complex128, or uint8 crosses as raw bytes. Each worker views the same array in shared memory and reads its elements directly, so `x` is never serialized:

``` python
import numpy as np

with pymizu.Pool.create(4) as pool:
    result = pool.map(np.negative, np.arange(-5.0, 5.0)).collect()

result
```

    [np.float64(5.0),
     np.float64(4.0),
     np.float64(3.0),
     np.float64(2.0),
     np.float64(1.0),
     np.float64(-0.0),
     np.float64(-1.0),
     np.float64(-2.0),
     np.float64(-3.0),
     np.float64(-4.0)]

On Python workers with `stream=False`, [Pool.map()](../reference/pymizu.Pool.map.md) serializes a regular, C-contiguous `numpy.ndarray` that contains no Python objects as one array instead of a list. Each chunk or worker gets a private copy. Rows of a multi-dimensional array are writable views of that copy, and changes do not affect the original array or other workers.

## Mapping over a frame

A [`Frame`](../reference/Frame.md#pymizu.Frame) as `x` maps over its columns: the map has one element per column, in column order, and `fn` receives each column in the form [`to_dict()`](../reference/Frame.md#pymizu.Frame.to_dict) gives it.

``` python
import pyarrow as pa

table = pa.table({"a": np.arange(5.0), "b": np.arange(5.0) * 2})

with pymizu.Pool.create(4) as pool:
    sums = pool.map(np.sum, pymizu.Frame.from_arrow(table)).collect()

[float(v) for v in sums]
```

    [10.0, 20.0]

A frame past the shared-memory size floor (about 32 KiB) crosses in a shared-memory region of its own, separate from the map's. A frame that was itself received in shared memory, from a channel or as a task result, is used where it is, with no copy. Any other frame is written out once, however many workers run the map. Each worker then builds only the columns it runs:

| Column | What `fn` receives |
|----|----|
| float64, int32, int64, uint8 | A read-only numpy view of the shared pages (the view object itself without numpy) |
| bool, uint64 | A numpy array, built in the worker |
| String, factor | A list, built in the worker |
| Date, timestamp, duration | A numpy datetime array, built in the worker |

The views are read-only: copy a column before writing to it.

A frame below the floor, or one with a complex column, travels with the map's description instead. The whole frame is serialized once, and each worker builds its columns as private copies, which `fn` may write to. The two forms can differ in dtype for a column with nulls: an int32 column with nulls arrives as an int32 view from shared memory and as float64 from a copy, as [to_dict()](../reference/Frame.md#pymizu.Frame.to_dict) gives on either side of the floor.

Only an exact [Frame](../reference/Frame.md#pymizu.Frame) maps this way. A pyarrow or polars table is an ordinary iterable to [Pool.map](../reference/pymizu.Pool.map.md), so build the [Frame](../reference/Frame.md#pymizu.Frame) first with [Frame.from_arrow()](../reference/Frame.md#pymizu.Frame.from_arrow). A frame source needs Python workers, and it does not stream: `stream=True`, a [pymizu.call](../reference/call.md#pymizu.call) spec and `pool.starmap()` each raise `TypeError`. Seeds, `template=`, `n_chunks=` and the outcomes work as for any other map, with the column index as the element index.

## Unpacked elements (starmap)

`pool.starmap(fn, x)` unpacks each element of `x` as the call's positional arguments: `fn(*element, *args, **kwargs)`. This is the `multiprocessing.Pool.starmap` convention:

``` python
with pymizu.Pool.create(4) as pool:
    result = pool.starmap(pow, [(2, 10), (3, 3)]).collect()

result
```

    [1024, 27]

For the multi-iterable shape of `concurrent.futures.Executor.map`, zip the iterables first: `pool.starmap(fn, zip(xs, ys))`. Starmap needs Python workers: a [pymizu.call](../reference/call.md#pymizu.call) spec raises `TypeError`. A [Frame](../reference/Frame.md#pymizu.Frame) raises `TypeError` too: its elements are whole columns, which [Pool.map](../reference/pymizu.Pool.map.md) passes as single arguments. Everything else (seeding, templates, streaming, the outcomes) works as in [Pool.map](../reference/pymizu.Pool.map.md).

## Reproducible randomness

`seed=` (an int or bytes) gives every element its own deterministic stream of the stdlib `random` module. Element `i` is seeded from SHA-256 of the seed and `i`. Results are identical for any chunking, worker count, or steal order:

``` python
import random

def draw(i):
    return random.random()

with pymizu.Pool.create(4) as pool:
    a = pool.map(draw, range(100), seed=123).collect()
    b = pool.map(draw, range(100), seed=123, n_chunks=10).collect()
    print(a == b)
```

    True

Pass `seed=(seed, offset)` to shift every element's stream by `offset` positions, for maps split across runs or processes.

`seed=` covers the stdlib `random` module only. To draw from numpy, call [pymizu.current_rng()](../reference/current_rng.md#pymizu.current_rng) inside the task: the element's own `numpy.random.Generator`, derived from the same seed and created once per element:

``` python
def draw_np(i):
    return pymizu.current_rng().random()

with pymizu.Pool.create(4) as pool:
    a = pool.map(draw_np, range(100), seed=123).collect()
    b = pool.map(draw_np, range(100), seed=123, n_chunks=10).collect()
    print(a == b)
```

    True

The legacy `np.random.*` functions draw from the worker's shared global `RandomState`; a seeded map does not make them deterministic, and other RNG libraries (torch, jax) are out of scope. Also, a seeded map element must not submit and collect nested tasks: while a worker waits for nested results it runs other work -- possibly another map's batches mid-element -- which can wipe the element's [current_rng()](../reference/current_rng.md#pymizu.current_rng) stash. The stdlib streams survive.

## Templates

A `template=` example buffer (for example `np.empty(m, dtype=...)`) declares that every `fn` result is `m` values of that dtype. Workers write results directly into a shared `n x m` output area, so each result crosses the process boundary once, with no serialization. Each result must be a matching buffer; when `m == 1`, a plain Python scalar also works:

``` python
import math

with pymizu.Pool.create(4) as pool:
    result = pool.map(math.log1p, [1.0, 2.0, 3.0], template=np.empty(1)).collect()

result
```

    array([0.69314718, 1.09861229, 1.38629436])

With a template, `collect="copy"` (the default) returns the output as one numpy array of shape `(n, m)` -- `(n,)` when `m == 1` -- or a memoryview when numpy is not installed. The copy result is independent and writable. `collect="view"` returns the shared output area itself as a read-only zero-copy view, released when the view is garbage-collected. The view exports [\_\_arrow_c_array\_\_](../reference/pymizu.Factor.__arrow_c_array__.md), so an Arrow consumer such as pyarrow or polars wraps it without numpy. With numpy, reach the view through the result's `.base` (`arr.base` when `m == 1`, one link deeper when `m > 1`); without numpy, it is `mv.obj` on the memoryview.

## Streaming maps

With `stream=True`, the map does not write the whole of `x` to shared memory; it streams slices to workers as they take work. Slices travel as ordinary chunk tasks under a sliding submit/collect window: at most `min(n_chunks, 2 * live workers, free result slots)` tasks stay outstanding, so shared-memory use is bounded by `window x slice` instead of `sizeof(x)`. The chunk count defaults to `min(len(x), 32 * live workers)`; `n_chunks=` overrides it.

``` python
with pymizu.Pool.create(4) as pool:
    result = pool.map(abs, range(-5, 5), stream=True).collect()

result
```

    [5, 4, 3, 2, 1, 0, 1, 2, 3, 4]

Everything else (ordering, `template=` and `collect=`, `seed=` reproducibility, the errors) works as in the non-streaming map. Fixed chunks have two costs: the adaptive batch sizing is lost (raise `n_chunks=` to reduce skew), and slices are serialized like ordinary task payloads, so each chunk pays a submit's serialization cost instead of the zero-copy path a raw array gets. A streaming map with Python workers shares one description of the map with every worker, each read at most once. A [pymizu.call](../reference/call.md#pymizu.call) spec as `fn` streams too, over workers of any language. On a one-shot map, each chunk in the window writes its own small shared-memory region -- the slice plus the task that runs it, one runner per chunk -- removed as soon as the chunk completes, so shared-memory use stays bounded by the window rather than `sizeof(x)`. A prepared streaming spec map instead keeps one region per window slot and refills it between chunks and runs. Each chunk also writes its results separately, so they cannot combine into one view: `collect="view"` raises `TypeError` on a streaming spec map.

## Prepared maps

`pool.map_prepare()` stages a map once for repeated runs: the data is written to shared memory once, and each worker sets up the map once. Each `m.run()` then costs only the task submissions and the collection, reuses each worker's cached setup, and returns the run's handle:

``` python
with pymizu.Pool.create(4) as pool:
    with pool.map_prepare(abs, range(-5, 5)) as m:
        print(m.run().collect())
        print(m.run().collect())
```

    [5, 4, 3, 2, 1, 0, 1, 2, 3, 4]
    [5, 4, 3, 2, 1, 0, 1, 2, 3, 4]

`m.run(x=...)` replaces the data for that and later runs: a raw-array replacement of the same dtype and length copies over the old data in place; anything else is written out fresh. A streaming prepared map keeps `x` on the submitter, so a replacement of any shape re-slices. Only a length change under `template=` uses fresh shared memory, as does the run after one collected with `collect="view"` (the previous output area belongs to the returned view). A prepared streaming spec map requires a supported raw-buffer `x`, not a descriptor-carried list. A replacement of the same wire type and length keeps its window regions; any other replacement stages them fresh. A prepared map over a frame keeps the frame's shared memory for every run, so repeated runs write the frame once. A replacement frame with the same number of columns keeps the staged map and swaps only the frame's own shared memory, when both frames are past the size floor. A different column count, a frame below the floor on either side, or a change between a frame and any other value stages the map fresh. `m.run(seed=...)` reseeds the run's element streams and `m.run(collect=...)` chooses the result form -- both per-run options, because the seed travels with the run's tasks rather than the staged data.

## Nested maps

Maps nest: a task can start a map on its worker's own pool handle, via [pymizu.current_pool()](../reference/current_pool.md#pymizu.current_pool). The runner submissions land on the worker's own queue, and while the worker waits it runs its own runners while idle workers steal the rest -- a nested map cannot deadlock the pool.

``` python
def nested_total(parts):
    return sum(pymizu.current_pool().map(sum, parts).collect())

parts = [range(0, 250), range(250, 500), range(500, 750), range(750, 1000)]

with pymizu.Pool.create(4) as pool:
    total = pool.submit(nested_total, parts).collect()

total
```

    499500

(This example needs cloudpickle: `nested_total` is not an importable reference.)

A worker's first nested map claims a submitter slot. The default `max_submitters = 8` holds one slot for the creating process, so at most 7 workers can nest concurrently; raise `max_submitters` for wider fan-outs. Do not nest inside the element of a seeded map -- while a worker waits for nested results it runs other work, possibly another map's batches mid-element, which can wipe the element's [current_rng()](../reference/current_rng.md#pymizu.current_rng) stash. See [Reproducible randomness](#reproducible-randomness).

## Outcomes

- An error raised by `fn` re-raises as [pymizu.TaskError](../reference/TaskError.md#pymizu.TaskError) carrying the failing element's 0-based [index](../reference/pymizu.Factor.index.md). The map fails fast: the workers stop within about one batch.
- Worker death raises [pymizu.WorkerDiedError](../reference/WorkerDiedError.md#pymizu.WorkerDiedError) carrying the lost element ranges as `lost` (0-based half-open `(lo, hi)` pairs, possibly wider than what was lost).
- On `timeout=` expiry the outstanding work is cancelled and the `pymizu.TIMEOUT` sentinel is returned, not raised.
- Ctrl-C during a map cancels its outstanding tasks.

A map started inside a task runs on the worker's own pool handle via [pymizu.current_pool()](../reference/current_pool.md#pymizu.current_pool); a [pymizu.call](../reference/call.md#pymizu.call) spec as `fn` is the cross-language map (see [R interop](interop.md#mapping-over-a-foreign-pool)).
