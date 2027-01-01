# Changelog

All notable changes to pymizu are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A `torch.Tensor` crosses a channel, or a pool as a task argument or result,
  without pickling, with its dtype, shape and values intact. A slice that
  skips elements arrives contiguous; other layouts keep their strides. Past
  32 KB the receiver gets a `torch.Tensor` over shared memory with no copy.
  Sending a received tensor on moves no data, and one sent on as a numpy array
  arrives as a numpy array. The receiving process imports torch when the first
  tensor arrives. The dtypes are float16/32/64, bfloat16, int8/16/32/64,
  uint8/16/32/64, bool and complex64/128. A tensor of another dtype, such as
  complex32 or float8, still pickles, as does one that requires grad, is on
  another device or is a `torch.Tensor` subclass.
- A list, tuple or dict that holds a `torch.Tensor`, sent on a channel or
  returned from a task, crosses without pickling, with its large tensors,
  arrays and `Frame`s over shared memory. The same tensor in two places, or
  two views of one tensor, arrive as independent tensors, unless it was
  itself received over shared memory and is sent on unchanged: then both
  places share that memory.
- Tensors received over shared memory are writable, and an in-place write is
  visible to every process holding the same tensor. Nothing synchronizes
  concurrent access: use a single writer.
- A `torch.Tensor`, or any other array that exports DLPack without the
  buffer protocol or Arrow, crosses to an R peer that reads tensors, at the
  top level and inside lists and dicts. Other R peers decline it with
  `DeclinedError`.
- Arrow `date64` arrays and columns cross to R as `Date`, rejecting
  non-midnight values. `Frame.from_arrow()` preserves whole-day `date64`
  columns through Arrow export and pickle.
- The new `Factor` type preserves standalone R factors' levels, ordering and
  names across round trips, and exports to Arrow as a dictionary array.
- `Frame.from_arrow()` accepts ordered Arrow dictionary columns, including
  polars `Enum`, preserving ordering through Arrow export, pickle and sends.
- The new numpy-free `StringVector` list type preserves labels on character
  vectors and matrices exchanged between Python and R.
- `Pool.map()` and `Pool.map_prepare()` accept a `Frame` and map over its
  columns.
- `Pool.map_prepare()` accepts raw-buffer inputs with a `pymizu.call()` spec
  and `stream=True`, reusing the streaming window's shared memory across runs.
- `Channel.recv_batch_async()` receives a burst of channel messages as one
  list on one `asyncio.Future`.
- Source builds can enable debug assertions with `PYMIZU_DEBUG=1`, including
  combined test-hook and sanitizer builds. Default release builds are
  unchanged.
- `tools/verify_vendor.py` checks all vendored sources and interop fixtures
  without a sibling libmizu checkout.

### Changed

- The shared-memory wire format advances to version 2; peers using version 1
  fail at attach.
- Faster single `Channel.send()` and successful `Pool.submit()` calls.
- Faster `Pool.submit()` and task result publication for self-contained payloads.
- Faster nonblocking `Channel.recv_batch()` and asynchronous batch receives
  when only part of a batch is ready.
- Faster Arrow exports of `Frame`s, shared-memory views, and map views.
- Standalone R factors now arrive as `Factor`, not lists of strings; use
  `list(f)` or `f.to_list()` for labels. `Frame` factor columns are unchanged.
- Type checkers now infer result types from `PoolExecutor.submit()` and
  `PoolExecutor.map()`.
- Faster `Channel.send_batch()` for small integers.
- Faster Arrow conversion of numeric, temporal, boolean and dictionary columns
  on macOS.
- Faster channel sends and `Pool.submit()` arguments for NumPy arrays with
  more than one dimension, or of a fixed-width dtype other than float64,
  int32, int64, complex128 and uint8 (float32, bool, the narrow integers,
  ...). They no longer pickle, and past 32 KB they arrive as a writable
  array over shared memory. Several such arrays and tensors in one
  `Pool.submit()` call share one shared-memory region, which stays allocated
  while a worker keeps any of them.
- Faster `Pool.submit()` calls with more than one large array or `Frame`
  argument, or with one beside a callable defined in `__main__` or another
  long argument. The large arguments no longer pickle and are read in place.
- Faster channel and `Pool.submit()` round trips for NumPy arrays, pandas
  DataFrames, and similar objects. Received data is writable. Older workers
  reject the new task format with a standard task error.
- Faster sends of small Arrow tables and `Frame`s, especially with string or
  dictionary columns, wide schemas, custom row names, or R attributes.
- Faster receives of a `Frame` with thousands of columns.
- Clearer errors when sending ordered Arrow dictionaries to a peer without
  ordered-factor support.
- A `Frame` string column now always exports to Arrow as `large_string`.
  Columns of a frame built with `Frame.from_arrow()` or received below the
  shared-memory size floor exported as `string` before.
- Faster re-sends of a received `Frame` with unchanged string columns after
  a round trip through an Arrow consumer such as `pa.table(frame)`.
- Faster `Pool.map()` over large lists, float32 and multi-dimensional numpy
  arrays, and source specs, with faster collection, prepared replacement, and
  lower shared-memory use for non-prepared maps collected by value.
- Faster pickling of numeric, string, and factor `Frame` columns. Earlier
  versions cannot read these pickles.
- Faster sends of nested list, tuple, and dict payloads between Python
  processes. Both ends need this version: an older pymizu fails the
  receive of such a payload with "corrupt payload slot".
- Faster first task on a new pool: it no longer waits 10 to 25 ms while
  an idle worker loads numpy. Workers now load numpy only when a task or
  map needs it.
- Faster `Pool.submit_batch()` for short batches on an idle pool: a batch
  now wakes at most one idle worker per task, not every idle worker.
- Faster already-terminal `Pool.collect_any_async()`,
  `Pool.collect_all_async()`, and asynchronous map collection.
- Faster `Pool.collect_any()` when any task has finished and
  `Pool.collect_all()` when every task has finished.
- Faster reads of R logical and integer vectors when numpy is unavailable.

### Fixed

- Collecting a task cancelled with `Task.cancel()` now always raises
  `CancelledError`. It previously raised `MizuError` once a worker had passed
  the task.
- After `Pool.stop()`, submitting to the pool now raises `StoppedError` and
  collecting one of its tasks raises `CancelledError`.
- `Task.collect_async()`, `Pool.collect_all_async()`,
  `Pool.collect_any_async()` and awaited maps on a pool joined with
  `Pool.attach()` now raise `CancelledError` when the process that created the
  pool dies and no worker is left. They stayed pending before.
- A pool worker now responds more reliably to a `SIGINT` that arrives just after
  it finishes a task.
- `Pool.map()` no longer leaves work pending indefinitely when a worker dies
  and another worker remains alive.
- `Pool.submit()` now runs the intended callable when a function's module or
  qualified name has been changed. Cloudpickle's by-value registration is
  also honored when submitting functions.
- Numpy scalars and 0-d arrays passed to `Pool.submit()` now reach the task
  unchanged. They arrived as one-element arrays, and `np.datetime64` and
  `np.timedelta64` values as arrays of raw bytes.
- Python channel and task round trips now preserve `bytearray` values as
  writable `bytearray` objects.
- Malformed incoming payloads are now rejected cleanly instead of being
  misreported as missing or returning unrelated data.
- A cancelled task now releases the shared memory of its arguments at the
  pool's next submit. Repeated cancels no longer accumulate it.
- Fixed incorrect `Pool.map(stream=True)` results for typed buffer inputs such
  as `array.array`, including prepared streaming maps.
- `Pool.map()` template results collected with `collect="copy"` were read-only
  on most paths and are now writable on all of them.
- Rebuilding a `Frame` with string data or factor levels beyond the supported
  int32 layout now raises an informative size error instead of narrowing an
  offset.
- Received zero-copy views now fail to open if their payload pages cannot be
  made read-only, rather than returning a writable view.
- Re-sending a nested `Frame` after passing it to an Arrow consumer such as
  `pa.table()` no longer sends its outer list or dict instead of the frame.
- Fixed `Channel.send()` and task submission publishing partial payloads
  after a writer failure; later operations now proceed normally.
- Fixed a possible overflow when recovering lost `Pool.map()` results with
  very large batch histories.
- Fixed `Pool.map()` with a multi-element template raising `TypeError`
  during collection when numpy is unavailable.
- `Pool.map(stream=True)` with a `pymizu.call()` spec no longer retains
  completed chunk regions on Python workers.
- `cancel()` on a collected map handle no longer disrupts a later run
  of the same prepared map.
- A `PoolExecutor` no longer leaves task futures unresolved when a submission
  races its transition to idle.
- Closing a chunked `PoolExecutor.map()` result iterator now reliably cancels
  its pending chunks.
- An allocation failure during `PoolExecutor` submission no longer leaves
  an unowned task running or a stale asynchronous waiter behind.
- Rejecting a malformed incoming R data frame no longer leaks Python
  references.
- Fixed failed `Channel.recv_async()` calls under `python -O` interfering
  with later receives.
- `Channel.drop` now returns `None` for channels created with
  `Channel.create()` instead of raising `AttributeError`.

### Removed

- Dropped Python 3.10 (end of life in October 2026) and 3.11. pymizu now
  requires Python 3.12 or later; pip on either older version installs the
  last compatible release.

## [0.1.1] - 2026-11-12

### Changed

- Faster `import pymizu`; optional features now load on first use.
- Faster sends, receives, and pool task round-trips across the board:
  wheels (and source builds) now compile with `-O3` and link-time
  optimization (thin LTO on Windows), and the extension no longer
  exports internal symbols.
- Faster pool and channel operations: task submit and collect,
  `Pool.map()`, `PoolExecutor` submission, channel receives, and
  receiving pickled or numpy-vector payloads.
- Faster `Pool.collect_any()` and `Pool.collect_all()` for collections of
  up to 16 tasks.
- Faster `Frame.from_arrow()` on chunked or sliced input with date,
  timestamp, duration, dictionary, uint64 or string columns.
- Much faster `Pool.submit()` with a received `Frame` as an argument: it
  now crosses by reference, and a task can take several such frames
  without falling back to a copy.
- Much faster frame relay: sends of a frame larger than 64 MB no
  longer create a fresh shared-memory region per send.
- Faster repeated sends of the same `Frame` — much faster when its
  columns have no nulls.
- Faster repeated Arrow exports of a received view or a view-collected
  `Pool.map()` result (e.g. `pa.array(view)`).
- Faster sends of small list, tuple, and dict payloads between Python
  processes.
- Faster `Pool.submit()`: repeated submits of the same callable,
  `pymizu.call()` spec tasks, and tasks with buffer-protocol arguments
  such as numpy arrays.
- Faster task-fn resolution on workers, notably on a module's first use
  per worker.
- Faster `Pool.map()`: per-element dispatch (particularly with no extra
  arguments), result publishing on smaller runs, and collection of
  numpy-scalar results, which no longer pass through pickle.
- Faster `PoolExecutor` submission and resolution of large bursts of
  outstanding futures.
- `PoolExecutor.map()` now honors `chunksize` and `buffersize` like
  `ProcessPoolExecutor`, including lazy input consumption and bounded pending
  tasks when a buffer size is set.
- `Task.collect_async()` and `await task` are much faster for tasks
  that finish between awaits.
- Faster sends to R peers of top-level scalars, nested list, tuple, or
  dict payloads, and int64 numpy arrays; much faster sends of Arrow
  columns with nulls and dictionary (factor) columns.
- Faster `spin=True` channel waits.
- Faster first reads of large zero-copy task arguments and views on
  Linux.
- Faster sends to R peers of Arrow string, dictionary, and temporal arrays.
- Much faster sends of large `Frame` objects to R peers.

### Fixed

- Fixed `Pool.stop()` often waiting an extra 50 ms after its workers had
  exited cleanly.
- Fixed sending a `Frame` taken from a list or dict received from an R
  peer: the peer received the whole container, not the one frame.
- Fixed `Channel.send()` to an R peer rejecting `pyarrow.RecordBatch`,
  `pyarrow.StructArray`, and nanoarrow struct arrays with `TypeError`.
- Fixed `Channel.send()` to an R peer rejecting fixed-width Arrow arrays
  longer than 2^31 - 1 elements.
- Fixed a rare `PoolExecutor` future failing with "task handle already
  collected" when a task finished as it was submitted.
- Fixed `PoolExecutor.submit()` and large executor maps raising
  `SlotsExhaustedError` when the result table filled; user-thread submissions
  now wait for the executor to free a slot.
- Fixed a corrupt stream sent to a Python peer when a list, tuple, or
  dict contained a `str` or `bytes` item larger than 4 GiB; the payload
  now falls back to pickle and arrives intact.
- Fixed a `KeyError` when a worker or collector without numpy received a
  complex map `x` or template from an R host; it now raises an
  informative error.
- Fixed `Pool.map(stream=True)` silently deriving wrong RNG streams on
  R workers when the seed offset plus `len(x)` exceeded 2^53; this now
  raises at the call site.
- Fixed a rare deadlock where `Pool.stop()` could hang indefinitely
  when a `PoolExecutor` wrapped the pool.
- Fixed a rare hang of `Pool.collect_any_async()`,
  `Pool.collect_all_async()`, or an awaited map when the pool was used
  from a new event loop after a previous one closed (for example
  back-to-back `asyncio.run()` calls).
- Fixed a rare crash when unpickling a `Frame` under memory pressure.

## [0.1.0] - 2026-11-04

### Added

First public release.

- `Channel`: lock-free SPSC shared-memory channels between Python
  processes — or between Python and an R peer — with batching, a
  serialization-free raw tier for buffers and numpy arrays, and
  sentinel outcomes (`FULL`, `TIMEOUT`, `CLOSED`, `PEER_GONE`) for a
  full ring, timeout, close, or peer death.
- `Pool`: work-stealing task pools over spawned workers —
  `submit_batch`, `collect_any` / `collect_all`, worker retirement and
  respawn, nested submits from inside a task, and classed remote
  errors instead of pickled exceptions.
- `Pool.map()`: a parallel map — streaming and prepared maps,
  `template=` output areas with a zero-copy `collect="view"`, and
  reproducible per-element random streams (`seed=`).
- Zero-copy arrays — received vectors arrive as views over the shared
  pages for memoryview, numpy, and Arrow consumers, and a view sent on
  again crosses by reference.
- Arrow and data frame interchange — any Arrow C Stream producer
  (pyarrow, polars, duckdb) crosses as one shared-memory region with
  full type fidelity, and `Frame` is the data frame's Python home.
- R interop — channels and pools mix with R processes running mizu:
  `r_launcher()` spawns peers and workers, `pymizu.call()` task specs
  drive them, labeled arrays cross via `DimArray`, and int64 is a
  native wire type on both sides.
- Event-driven asyncio — `Channel.recv_async()` and async iteration,
  `await` on tasks and maps, and `Pool.collect_any_async()` /
  `collect_all_async()` — no polling and no extra threads.
- `PoolExecutor`: a drop-in `concurrent.futures` adapter — futures
  resolve event-driven off the pool's notify endpoint, with
  thread-free `asyncio.wrap_future` interop.
- Agent skill — an agent skill for AI coding assistants ships at
  `skills/pymizu` and on the documentation site.
- Housekeeping — `prune()` reclaims shared memory orphaned by dead
  processes; `default_pool()` / `using_pool()` manage a process-wide
  default pool.
