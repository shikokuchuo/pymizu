# Event-driven surface (asyncio)

Python binding sources: `src/_pymizu.c` (`MizuNotify`), `python/pymizu/_aio.py`, and `_executor.py`. Core contracts: `../libmizu/DESIGN.md`.

## Notify bridge, verbs, and discipline

The surface uses vendored `mizu_ext.h` notify endpoints `mizu_channel_notify_*`, `mizu_pool_notify_*`, and `mizu_pool_task_notify`, without polling or threads beyond the core listener. Clear-on-send gives one wake per idle-to-data transition.

- Each armed handle has one `MizuNotify`: captured loop (`NULL` for direct mode), coalesce CAS, create/armed/scheduled refs, and live-record registry for `Py_AtExit` fini.
- The watch callback takes the GIL and schedules a trampoline with `loop.call_soon_threadsafe`; `RuntimeError` means closed loop and disarms. Loop-free executor direct arms drain in the callback.
- `_aio.py` owns the channel recv FIFO, one-Future collections/maps, and the 2048-item or approximately 1 ms drain quantum before `loop.call_soon` rescheduling. Lazy verb imports keep asyncio out of `import pymizu`.
- `_recv_burst` sizes results from nonzero availability; an empty probe still calls core so late arrival or terminal verdict is not replaced by local timeout.

Single-task waiters stay in C except when pending:

- `Task.collect_async()` enrolls (flag and announce) and probes terminal in C. Published tasks collect at 0 and settle a fresh `_WaiterFuture` without an arm or Python frame; only pending tasks call `_aio._collect_async_pending` to arm, register, and re-check one entry.
- The GC-traversed/cleared C registry on `_Pool`, following mizu's `notify_r.c`, caches each task's `mizu_task` word beside its flag-release handle and future.
- `_singles_add` registers and re-checks; `_singles_remove` detaches; `_singles_fail` fails all; `_pump_singles(max)` collects at 0 and settles terminal entries up to the remaining quantum.

Public verbs: `Channel.recv_async()` and `async for` (terminal sentinels); `await task` and `Task.collect_async()` (flattened remote error); `Pool.collect_any_async()` and `collect_all_async()` (sync semantics, including `index`); and map-handle `await`.

### Ordering and lifetime rules

- Enrollment announces `_task_notify(tasks, 1)`, probes only new tasks, arms, then re-checks only that enrollment. Published tasks settle at the call site; every other slot's publish rides the armed word's wake.
- `_tasks_enroll(tasks, any, settle_cancelled)`: any/all collections pass `settle_cancelled`, so a set holding an already cancelled task (`task_cancelled`, see `pool.md`) returns ready with nothing flagged or announced and the settle collect reports `CancelledError`. Maps do not pass it.
- Resolve, reject, or detach withdraws every announce and restores each slot's one-writer regime, making detached tasks blocking-collectible. Future cancellation only detaches, never cancels task or map.
- The pool arm is sticky when the pump empties the set; a wake finding no enrollment disarms, costing one spurious pass per idle period. Teardown and loop changes also disarm; detaches never do.
- Enrolled tasks carry C `async_pending` and refuse blocking collects or re-enrollment with "one consumer per result"; promise-armed map handles refuse blocking `collect()`. Executor announces omit the flag: an outside collect claims the wake, and its future fails with "already collected" next wake.
- Each drain pass re-arms the edge-triggered word and re-scans until nothing new appears. Pool scanning is one `_pump_singles` C call per pass; collections use `_tasks_terminal_set` on their tasks.
- Streaming maps refuse `collect_async()` because their sliding window needs the blocking turn loop.
- Facade `destroy()` and `close()` settle pending futures via `call_soon_threadsafe` (asyncio futures are loop-thread-confined), skipping closed loops. `Pool.destroy()` runs facade `_destroy_hooks`; the executor registers one to fail outstanding futures because destroy publishes nothing and cannot wake its drain.
- Direct-drain handle teardown runs on the listener thread. Core watch stop deadlocks inside its watched callback during queue-drain synchronization, so `notify_cb_active` TLS in `_pymizu.c` hands teardown to a detached thread; its unwatch parks on handler completion.

## `PoolExecutor`

`PoolExecutor` has no drain thread or polling collect bound: watch/scan resolves stdlib futures in the listener callback. Thread-safe `Future.set_result` lets `asyncio.wrap_future` avoid another thread; done callbacks run on the listener thread like stdlib executor management callbacks.

- `_TaskFuture.cancel()` immediately detaches from the outstanding set; a cancelled queued task frees CANCEL->FREE without publishing or waking.
- `submit()` uses `_exec_submit` to fuse submit, slot announce, and terminal re-check in C; the facade path retains `call` specs and callable gate. Terminal-at-submit resolves inline.
- One `_tasks_collect_terminal` scans the outstanding snapshot, collects each terminal task at 0, and captures per-row exceptions; Python pops the dict and calls `_resolve` per result.
- The empty-outstanding check and disarm hold `_cond` throughout, serializing with `submit()`: a submission either enters the snapshot or rearms after the disarm, so an idle transition cannot strand its future.

## Owner death

Core arm/task announce cancels an orphaned pool's live tasks before re-check. A drain woken by owner death or later enrollment rejects with `CancelledError`. A racing submit may publish afterward, leaving its future unsettled.
