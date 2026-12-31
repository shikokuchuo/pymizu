# Pool and handle mechanics

Sources: `src/_pymizu.c`, `python/pymizu/__init__.py`.
Core protocol facts are normative in `../libmizu/DESIGN.md`; update this note with behavior changes.

## Pool surface

- Pool also exposes `submit_batch`, `collect_any`, `collect_all`, `retire`, `spawn_workers`, and submitter `attach(token)`.
- `submit_batch` takes zero-argument callables; bind args with `functools.partial`.
  Bound args ride in its pickle, so a bound Frame crosses by value, never FRAMEREF.
- `mizu_pool_set_trace` installs a calling-thread, submit-side trace hook; `None` removes it. Hook errors are unraisable.
- `pymizu.prune()` runs the vendored reaper for `/mizu_` regions orphaned by dead creators; hard kills run no finalizers.
- `pymizu.current_pool()` binds the worker's own handle inside a task for nested submit/collect.

## Task errors

Task errors cross as bounded worker `(type, message, traceback)` envelopes, never pickled exceptions; unpicklable results become ERR.
Lone-surrogate text, such as an `OSError`'s undecodable path, crosses backslash-escaped rather than blank.

## Join tokens

Join tokens use `<pid hex>_<counter hex>`, the only documented identity; full-name prefixes are platform plumbing.
Facade `_token_of` attaches also accept pasted full names.
C verbs and child/worker argv accept only `^[0-9a-f]+_[0-9a-f]+$`; children prepend compiled-in `/mizu_`.

## GIL policy

- Submitters release the GIL around every park/wait; `check` reacquires it for `PyErr_CheckSignals()`.
- Exec-capable workers hold the GIL through collect and register around-park `park`, dropping it for each bounded sleep.
- Either role's single submit first tries zero-timeout with GIL held; only FULL with nonzero timeout enters sliced wait.
  Space wait precedes staging, so retry cannot duplicate a reducer; zero timeout ends after this attempt.
  Batch verbs and executor fused submit are excluded.
- Workers register idle `sweep` hook `py_sweep`, clearing `pymizu._map._ctx_cache` so parked workers hold no map-region mappings or view-x loans.
  It reads `pymizu._map` from `sys.modules`, never imports it; any import there, including numpy, occurs at first park and stalls the first task.

## Garbage collection

`_Pool`/`_Task` use `Py_TPFLAGS_HAVE_GC` and traverse; `_Pool` clears `trace_fn`, so a closing-over trace hook does not pin its pool.

## Split waiter and stop gate

Submitters set `MIZU_BINDING_SPLIT_WAITER`; workers clear it.
While user threads submit, the executor drains collects on its listener thread; every collect-side release goes to the submitting thread instead of a shared free list.

`pool_stop_gate` implements stop; `Pool.stop()` releases the mapping inside its core call.
Role guards fence only parking/producing verbs.
Stop raises GIL-guarded `stopping` and waits for in-flight drain; every `pool_get` parks on that word until stop returns.
Any-thread cancel, state, and task finalizer short-circuit to the released-pool answer.

## Cancel and stop outcomes

- A worker frees a cancelled slot (CANCEL to FREE) at its skip or publish; core then reads the handle as collected. A successful `Task.cancel()` therefore sets `cancelled` on the handle.
- `task_cancelled()`: that flag, or the pool's `stopped`. Such a handle is terminal with no core call: `collect()` raises `CancelledError`, `collect_async()` settles a fresh waiter with it, and `state` reads `cancel`.
- `tasks_get` records the first cancelled handle. `collect_any` hands core only the handles ahead of it, timeout 0, then reports the cancel with its index.
- `collect_all` raises at once, consuming only the reported handle: the first ERR/CANCEL/LOST ahead of the cancelled handle, else the cancel. DIED ahead is not claimed: a take-back can still make it a result.
- Cancels with no flag (owner stop or death seen by an attached submitter) can still read as collected.
- `Pool.stop()` sets `stopped`; the core handle stays allocated, released. The submit family, `_worker_ident` and `_map_caps` unwrap through `pool_get_running` and raise `StoppedError`. Inspection verbs keep the closed-handle `MizuError`.

## Private constants

- `_pymizu` exposes canonical private `MIZU_*`/`PYMIZU_*` integers plus `MIZU_MORSEL_T_TARGET`; `_pymizu.pyi` matches.
  Tests and import-time production caches use them. No top-level re-exports or aliases.
- `tests/test_constants.py` independently pins every value; hand-author literal wire/corpus expectations rather than computing them from constants.
- Vendored `layout.txt`, `policy-parity.txt`, and `attribute-shapes.txt` drive standalone layout, scheduling-policy, and attribute-read-gate conformance without R or sibling checkouts.

## Interrupts

`py_check` throttles `PyErr_CheckSignals()` to once per millisecond for the spin channel loop; workers register `py_worker_check`.
The core worker loop polls per task, empty spin, and park; a skipped call can park with SIGINT pending.
A signal between park announce and kernel wait is seen only at next wake.
