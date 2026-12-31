# Event-driven surface (asyncio)

Sources: `src/_pymizu.c` (`MizuNotify`), `python/pymizu/_aio.py`, `python/pymizu/_executor.py`.
This file covers the Python binding.
Core protocol facts (wire format, parker, notify endpoints, payload tiers, the 'I'
interchange codec, retain table, zero-copy, pool mechanics, morsel protocol) are
normative in `../libmizu/DESIGN.md`.
Keep this file current in the same change that alters the behaviour it describes.

## Notify bridge, verbs and discipline

Event-driven surface (asyncio, over the core's notify endpoints —
`mizu_channel_notify_*` / `mizu_pool_notify_*` / `mizu_pool_task_notify`
in the vendored `mizu_ext.h`): no polling, no threads beyond the core's
listener machinery; a burst collapses to one wake per idle-to-data
transition (clear-on-send). The split: `_pymizu.c` owns a `MizuNotify`
record per armed handle (captured loop or NULL for the direct mode,
a coalesce CAS, refs create/armed/scheduled, the live-record registry
for the `Py_AtExit` fini); the watch callback takes the GIL and either
schedules a trampoline via `loop.call_soon_threadsafe` (a `RuntimeError`
there is a closed loop: disarm) or, for the executor's loop-free arm,
calls the drain in place. `python/pymizu/_aio.py` is the drain half —
the channel recv FIFO, the one-Future collections
(`collect_any_async` / `collect_all_async` / maps), the bounded drain
quantum (2048 items or ~1 ms per callback, `loop.call_soon`
re-schedule) — imported lazily by the verbs so `import pymizu` never
pays for asyncio. `_recv_burst` sizes its result from nonzero availability,
but an empty probe still calls the core so a late arrival or terminal verdict
is not replaced by a local timeout. Single-task waiters are C-side end to end:
`Task.collect_async()` enrolls (flag + announce) and probes terminal in
C, and an already-published task collects at 0 and settles a fresh
`_WaiterFuture` with no arm cycle and no Python frame; only the pending
half calls back into `_aio._collect_async_pending` (arm, register,
re-check the one entry). The registry is a C array on the `_Pool`
object (the mizu `notify_r.c` form: each entry caches the task's
`mizu_task` word for the scan beside the handle for the flag release
and the future), GC-traversed and -cleared like `trace_fn`, with four
verbs: `_singles_add` (register + the one-entry re-check),
`_singles_remove` (the detach), `_singles_fail` (the fail-all sweep),
and `_pump_singles(max)` (the per-wake scan: collect at 0 and settle
every terminal entry, capped at the quantum's remainder). Verbs:
`Channel.recv_async()` + `async for` (terminals stay sentinel VALUES),
`await task` / `Task.collect_async()` (raises the flattened remote
error), `Pool.collect_any_async()` / `collect_all_async()` (sync-verb
semantics incl. `index`), `await` a map handle. Discipline:
- Enrollment is announce (`_task_notify(tasks, 1)`), then a terminal
  probe of the new tasks only, and only then the arm — an
  already-published task settles at the call site with no arm cycle at
  all, and the post-arm re-check again covers the new enrollment only
  (every other slot's publish rides the armed word's wake). Settle
  (resolve/reject/detach) withdraws every announce, restoring each
  slot's one-writer regime — a detached task is blocking-collectible
  again. Cancelling a Future only detaches, never cancels the task/map.
- The pool arm is sticky: the pump's emptied set leaves it standing for
  the next enrollment to reuse (an arm+disarm pair per await was a
  quarter of the sequential collect_async row); only a wake that finds
  nothing enrolled disarms (one spurious pass per idle period), plus
  the teardown and loop-change paths. Detaches never disarm.
- One consumer per result: an enrolled task carries the C
  `async_pending` flag and refuses blocking collects and a second
  enrollment ("one consumer per result"); a promise-armed map handle
  likewise refuses a blocking `collect()`. The executor does NOT use
  the flag (announces only): an outside collect of its task degrades
  gracefully — the outside collect claims the slot's wake, the
  executor's future fails "already collected" on the next wake.
- Drains re-arm the edge-triggered word per pass and re-scan until a
  pass finds nothing new (the announce/recheck transplant); the pool
  scan is one `_pump_singles` C call per pass over the enrolled words
  (collections scan their own tasks with `_tasks_terminal_set`).
- Streaming maps refuse `collect_async()` (the sliding window needs
  the blocking turn loop).
- Facade `destroy()`/`close()` settle pending futures through
  `call_soon_threadsafe` (asyncio futures are loop-thread-confined);
  futures on a closed loop are skipped on settle. `Pool.destroy()`
  additionally runs the facade's `_destroy_hooks` — the executor
  registers one to fail its outstanding futures (a destroy publishes
  nothing, so no wake would ever reach its drain).
- Deadlock guard: a handle teardown landing inside the direct-mode
  drain (on the listener thread) would run the core's watch stop from
  inside the watched callback — its queue-drain sync deadlocks. The
  teardown hands off to a detached thread then (`notify_cb_active`
  TLS marker in `_pymizu.c`); the handoff's unwatch parks on the
  handler's completion as designed.

## `PoolExecutor`

`PoolExecutor` has no drain thread: the same watch+scan resolves
stdlib futures in the listener callback (`Future.set_result` is
thread-safe by design), so `asyncio.wrap_future` is thread-free and no polling collect bound applies. Done callbacks run on the listener
thread (the stdlib executors' management-thread discipline).
`_TaskFuture.cancel()` also detaches the task from the outstanding
set at once (a cancelled queued task frees CANCEL->FREE with no
publish, so no wake would ever cover it). Its hot path is two fused
verbs: `submit()` rides `_exec_submit` (submit + per-slot announce +
the terminal re-check in one C call; the facade path stays for `call`
specs and the callable gate), resolving a terminal-at-submit task
inline with no drain pass, and the drain's scan is one
`_tasks_collect_terminal` call over the outstanding snapshot (collect
at 0 per terminal task, the exception captured per row) with the dict
pop and `_resolve` per result in Python.

## Owner death

The core's arm and task announce cancel an orphaned pool's live tasks before
the re-check that follows them, so the drain woken by the owner's death, or an
enrollment after it, rejects with `CancelledError`. A submit that races that
cancel can publish after it, and its future may then never settle.
