# Pool and handle mechanics

Sources: `src/_pymizu.c`, `python/pymizu/__init__.py`.
This file covers the Python binding.
Core protocol facts (wire format, parker, notify endpoints, payload tiers, the 'I'
interchange codec, retain table, zero-copy, pool mechanics, morsel protocol) are
normative in `../libmizu/DESIGN.md`.
Keep this file current in the same change that alters the behaviour it describes.

## Pool surface

Pool surface beyond submit/collect: `submit_batch`,
`collect_any`/`collect_all`, `retire`/`spawn_workers`, submitter
`attach(token)`, and a trace hook (`mizu_pool_set_trace`: submit-side
events on the calling thread, removed with None, hook errors
unraisable). `submit_batch` items are zero-arg callables (bind
arguments with `functools.partial`), so their arguments ride the
callable's own pickle — a frame bound there crosses by value, never
FRAMEREF. Module-level `pymizu.prune()` runs the vendored reaper,
reclaiming `/mizu_` regions orphaned by dead creators (a hard-killed
process runs no finalizers).

`pymizu.current_pool()` binds the worker's own handle inside a task
(nested submit/collect).

## Task errors

A task error crosses as the worker's constructed, bounded (type,
message, traceback) envelope — never a pickled exception instance; an
unpicklable result recovers as the task's ERR. Text carrying a lone
surrogate (an `OSError`'s undecodable path) crosses
backslash-escaped, never blanked.

## Join tokens

Join tokens: `<pid hex>_<counter hex>` — the single documented
identity (the full region name's prefix is platform plumbing). The
facade attaches (`_token_of`) also extract the token from a pasted
full name; the C verbs and child/worker argv stay strict
(`^[0-9a-f]+_[0-9a-f]+$`); children prepend their compiled-in
`/mizu_` prefix.

## GIL policy

GIL policy (per handle kind): submitter handles release the GIL around
every park/wait and reacquire it in the `check` hook for
`PyErr_CheckSignals()`; worker (exec-capable) handles hold the GIL
through collect and register the core's around-park `park` hook, which
drops the GIL for each bounded sleep. Single submit first makes one
zero-timeout attempt with the GIL held on either role. Only FULL with a
nonzero timeout enters the existing sliced wait, whose space wait precedes
staging, so the retry cannot duplicate a reducer. A zero timeout ends after
the first attempt; batch verbs and the executor's fused submit are unchanged.
Worker handles also register the core's idle `sweep` hook
(`py_sweep`): it clears the Python-side map context cache
(`pymizu._map._ctx_cache`), so a parked worker holds no
map-region mappings or view-x zc loans. The hook reads `pymizu._map`
from `sys.modules` and never imports it: an import there (numpy with
it) lands on the worker's first park and stalls its first task.

## Garbage collection

The `_Pool` and `_Task` handle types participate in the cyclic GC
(`Py_TPFLAGS_HAVE_GC` + traverse; `_Pool` clears `trace_fn`), so a trace hook closing over its pool does not pin it.

## Split waiter and the stop gate

Pool submitter bindings
set `MIZU_BINDING_SPLIT_WAITER`: the executor's drain
collects on the listener thread while user threads submit, and the flag
makes the core hand every collect-side release to the submitting thread
instead of sharing the free list (worker bindings leave it clear). The
stop gate (`pool_stop_gate` in `_pymizu.c`): `Pool.stop()` releases the
mapping inside its core call, and the role guards fence only parking and
producing verbs, so the stop raises a GIL-guarded `stopping` word, waits
for the in-flight count to drain, and every `pool_get` parks on the word
until the stop returns (the any-thread trio — cancel, state, the task
finalizer — short-circuits to the released-pool answer instead).

## Private constants

Private constants: `_pymizu` exposes the canonical `MIZU_*` and
`PYMIZU_*` integer constants (plus `MIZU_MORSEL_T_TARGET`) used by the
binding's tests and import-time production caches; `_pymizu.pyi` carries
the same complete set. They stay private — no top-level re-exports or
alias spellings. `tests/test_constants.py` pins every value independently,
while literal wire and corpus expectations stay hand-authored rather than
being computed from those constants. The vendored `layout.txt`,
`policy-parity.txt`, and `attribute-shapes.txt` fixtures drive the
standalone layout, scheduling-policy, and attribute-read-gate conformance
tests without R or a sibling checkout.

## Interrupts

`py_check` throttles `PyErr_CheckSignals()` to once per millisecond, for the
spin channel's loop. A worker handle registers `py_worker_check` instead: the
core's worker loop polls once per task, per empty spin and per park, so a
skipped call could let a worker park on a pending SIGINT. A signal landing
between the park announce and the kernel wait is seen only at the next wake.
