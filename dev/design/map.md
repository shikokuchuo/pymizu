# `Pool.map`

Sources: `src/map.c`, `src/pymap.h`, `python/pymizu/_map.py`, and the vendored core's `morsel.c`.
This file covers the Python binding.
Core protocol facts (wire format, parker, notify endpoints, payload tiers, the 'I'
interchange codec, retain table, zero-copy, pool mechanics, morsel protocol) are
normative in `../libmizu/DESIGN.md`.
Keep this file current in the same change that alters the behaviour it describes.

## Conventions

Map conventions (`src/map.c`, `python/pymizu/_map.py`):
- Handle-first (mirrors mizu): `Pool.map()` /
  `Pool.starmap()` / `PreparedMap.run()` stage + submit and return a
  `_Map` handle immediately — `handle.collect()` blocks (list, or the
  `_MapOutView` with `collect="view"`), `handle.collect_async()` /
  `await handle` resolves one Future (never on a stream map),
  `handle.cancel()` sets the morsel fail-fast word and cancels the
  outstanding tasks (`CancelledError` settles a pending collect), and
  a dropped uncollected handle cancels at GC. One collection per
  handle. The `timeout=` of `map()`/`run()` bounds SUBMISSION only
  (mid-submit expiry returns the `TIMEOUT` sentinel, no handle); the
  collection deadline is `collect(timeout=)`.
- `_Map` holds the run state for its kind — `empty` (no region or
  tasks), `blob` (inline chunk tasks), `region` (morsel runners),
  `stream` (a `_StreamWindow` / `_StreamWindowSpec`, the sliding
  submit/collect windows split into `refill()` at map time and
  `drive()` at collect) — plus the run's resolved `seed` /
  `collect_mode` (named for the `_Map.collect()` method, which a
  `collect` slot would shadow) and an optional `PreparedMap`
  back-ref: a clean value collect keeps the stage for the O(1)
  re-arm, a view collect hands the region to the view, an unclean
  run drops it (the next run restages fresh).
- Same-language streaming chunk tasks carry the input's raw wire tag.
  For non-byte buffers, unless the decoded slice is already an ndarray,
  `_stream_chunk` restores typed indexing through `_raw_accessor` over a
  byte-cast memoryview.
- The one-shot (`pool_map`) and prepared (`PreparedMap`) entries
  share the one path: `_Plan` (the fn/spec, args, template, and
  chunks gates — a bad `chunks` raises even on an empty x,
  identically from both entries), `_probe_x` (the raw-x gate),
  `_write_desc` (the descriptor), `_morsel_geometry`, and
  `_gather_out` (the template gather; its ownership-transfer flag
  tells the caller to skip the unlink). The seed shape checks live in
  `_seed_pair`; `_seed_spec` (the bytes form) and `_seed_wire` (the
  spec map's i64 pair) build on it. Seed and collect are NOT plan
  state: `_resolve_seed` / `_resolve_collect` gate them per run — at
  `map()` for the one-shot, at `run()` for a prepared map — and the
  run's `_Map` handle carries the resolved forms.
- One fresh region per map (the core-owned `MIZU_MORSEL_MAGIC`,
  `MIZU_ABI_VERSION`-keyed).
  The protocol half — header layout, CLAIM-word claim CAS, AIMD sizing,
  reset/trim, cancel, lost-set scan — is the core's morsel module
  (`mizu_morsel_*`, vendored `morsel.c`; one layout for both bindings). Runners are ordinary tasks submitted with
  `MIZU_ENTRY_RUNNER` via `_Pool._submit_runner`.
- Runner results ride the typed map-result codec (tag 'm'): `_runner`
  returns `_pymizu._map_result(hist, vals-or-None)`, and the blob
  path's `_chunk` and the streaming `_stream_chunk` return
  `_pymizu._batch_result(batch)` — the three producers. The marker
  decodes to today's plain objects on the submitter, so the consumers
  (`_collect_region`'s splice, the blob branch of `Map._collect`,
  `_StreamWindow.drive`) are unchanged; `_runner_ix` inherits the
  marker from `_runner`, the stage hook's foreign unwrap keeping an R
  host on the 'I' writer's plain pair.
- Cross-language maps: a `pymizu.call` spec as
  `Pool.map()`'s `fn` always takes the region path (the blob path's
  chunk tasks are private frames). The descriptor is the `'I'` form
  (`_pymizu._map_desc_write` / `_map_desc_read`: `list[task, x|nil]`,
  the spec a nested kind 0/1 task tag); runners submit as kind-2
  task streams off the submit-private `_RunnerFrame`
  `(name, ordinal, generation, seed)`: both numeric fields validate as
  uint32 in C, `pymizu_ix_stage_runner` packs them only in C with
  `mizu_ix_runner_gen_pack()`, and the seed is nil or the
  `(seed, offset)` i64 pair. The exec hook dispatches kind 2, unpacks
  with `mizu_ix_runner_gen_unpack()` and calls
  `_map._runner_ix(name, ordinal, generation, seed)` — production
  Python never packs or unpacks the word — so the runner is always
  same-language as the worker; `_map_ctx`
  picks the descriptor reader on the first byte, with source-kind
  specs becoming per-element closures (`_source_fn`, the ast split
  hoisted per runner, the element bound as `x`). A spec map takes
  int seeds only (`_seed_wire`: bytes has no i64 form; R workers cap
  at R's int32 range, checked at the map entry). Foreign collects
  normalize the R workers' (morsel start, morsel count) histories to
  element spans (`_runs_to_spans`) for the splice and lost-set scan.
- A Frame x maps over its columns (`_probe_frame`, the exact-type arm of
  `_probe_x`; n is the column count). Native, non-streaming maps only:
  a spec fn, `stream=True` and `Pool.starmap()` raise `TypeError` at the
  entry. Two forms, decided by `_pymizu._frame_input(frame, inline_max)`:
  - *Native frame*: the helper returns a region-backed root Frame — x
    itself when it already is one, else one fresh standalone MIZL region
    written once (`dev/design/arrow.md`). The probe is
    `(_FRAME_PROBE, n)`, a private singleton no raw wire tag equals:
    every raw-probe consumer branches on `_is_frame_probe` before reading
    `probe[2]`. The map takes the region path with x omitted from the
    descriptor and from `_map_stage`, so the morsel region keeps
    `MIZU_MORSEL_X_DESC` and holds only the descriptor, the scheduling
    state and an output area. `_submit_runners` builds each runner as an
    ordinary `_task_frame(_frame_runner, (frame, name, ordinal, gen,
    seed), {})`, so the Frame crosses as a by-name FRAMEREF leaf
    (`dev/design/staging.md`). `_frame_runner` hands `_runner` a per-call
    `get`; the cached `_Ctx` of such a map has `get is None` and never
    holds the accessor, so an idle worker keeps no count on the input
    region. A seed offset past int64 crosses as its own pickle
    (`_frame_seed_arg`): the task codec would otherwise send the whole
    tuple, the Frame included, to pickle.
  - *Descriptor-carried*: the helper returns None (below the zero-copy
    gate, an export decline such as a complex column, or a failed region
    create). x becomes `_FrameCols(frame)`, probe None, and the map takes
    the generic path: the blob path when the pickle fits, else the region
    path with one descriptor pickle that every worker context reads once.
    The pickle is the Frame's own numpy-free form.
  Both forms index columns through `_FrameCols.__getitem__`, which calls
  `Frame._column(i)`: one `fcol_to_obj` per claimed element, in the worker
  that claims it. The submitter never materializes a column.
- The input Frame's holders: the run's `Map.xframe` (from submit until the
  run settles, aborts or is cancelled), a `PreparedMap._x` (until
  replacement or `close()`), and the runner tasks' pins. A pin releases
  at the submitter's next submit once its task is collected or the trim
  cancelled it unclaimed; a runner cancelled just after a worker claimed
  it releases at the first submit after that worker frees the slot; pool
  teardown releases every pin. A fresh input region unlinks when the last
  of these lets go of its root Frame, so its name outlives the collect
  until the pool's next submit, and a loop of maps holds a few input
  regions at most (one per worker still holding a cancelled claim, plus
  the current run's), not one per trimmed run.
- Prepared frame replacement (`_swap_x`'s exact-Frame arm, ahead of the
  raw fast path; it probes once and retargets through `_retarget`, since
  a second probe would write a second input region): native frame to
  native frame at the same column count keeps the map capsule and swaps
  `_x`, with the staged descriptor and geometry untouched. A different
  count, either side descriptor-carried, and any change between a Frame
  and a non-Frame restage.
- The region path reuses the blob probe's descriptor pickle when a
  descriptor-carried x missed the inline budget (`pool_map` passes `cand`
  to `_open_region`): the bytes are the region descriptor's own.
- A native, non-streaming exact `numpy.ndarray` that misses the raw-x gate
  stays whole in the pickled descriptor when C-contiguous and non-object,
  rather than becoming `list(x)`. Blob chunks and region worker contexts
  deserialize their own copies: N-D rows are writable views of one
  worker-private whole array, not shared-memory views. Spec and streaming
  maps keep the list fallback; prepared descriptor replacements restage so
  cached worker contexts cannot retain the old array. Preparation drops its
  source-array reference after serializing the descriptor; later runs and
  restages use the descriptor alone.
- The pool-signal capsule is worker-local only (raw addresses — a
  runner calls `_Pool._signals()` on its own handle, never one from
  the submitter). The cancel word is the fail-fast store, set by an
  erroring runner before its ERR publish and by the submitter on
  timeout/interrupt/death.
- The stage-side capsule destructor unlinks (GC backstop);
  `_map_close` is the explicit unlink after collect. Raw-x memoryviews
  own the context capsule through their exporter, independently of the
  worker context cache.
- A runner's error envelope carries the in-flight element index as a
  fourth tuple element (ordinary `submit` errors stay 3-tuples).
  Element ranges are 0-based half-open `[lo, hi)` on the Python side
  (R is 1-based inclusive).
- `Pool.map(template=...)` stages an n x m output area in the region
  (header `out_*` fields carved from the pad — the struct stays 128
  bytes). Runners write results in place (`pymap_write_value`: a
  matching buffer memcpys, an m == 1 Python scalar converts). Collect
  is one `_map_gather` memcpy into a bytearray, making the copy result
  writable, or, with `collect="view"`, a read-only `_MapOutView` exporter
  that owns the region capsule (unlink defers to view teardown; the stage
  side drops its reference without `_map_close`). An empty handle carries
  the resolved collect mode so its zero-length owner matches. A
  view-collected context's `view_owned` flag makes any explicit close after
  that transfer a no-op.
- Prepared maps: `Pool.map_prepare` stages the recipe once (fn,
  args, x, template, chunks, stream); `PreparedMap.run(x=, seed=,
  timeout=, collect=)` supplies the execution context per run —
  mirroring mizu's `mizu_map_run()` (the seed rides the run's runner
  payloads, never the staged region, so reseeding a run is free;
  `seed=None` runs unseeded whatever a previous run took). `run()`
  re-arms in O(1) (`_map_reset` bumps the generation and re-stamps
  the CLAIM array; the runner payload carries the run's generation,
  so a prior run's straggler fails its first-call CAS) and returns
  the run's `_Map` handle. A view-collected run restages into a
  fresh region.
- The element loop is Python (`_run_batch`, `_map_write` on the
  template path); the unseeded path runs one try around the loop and
  calls `fn(get(i))` directly when no args ride along (the index
  annotation unchanged). A C batch loop removes nothing further: the
  residual per-element cost is numpy scalar creation plus the user's
  fn call, which C cannot accelerate without numpy headers.
- `Pool.map(seed=...)`: deterministic per-element streams of the stdlib
  `random` module — `random.seed(SHA-256(seed_bytes + (i +
  offset).to_bytes(8, "little")))`; `seed=(seed, offset)` shifts every
  element's stream by `offset`. On a spec map the (seed, offset) pair
  crosses as i64s and the worker rebuilds `str(seed).encode("ascii")`
  — identical draws to a native int-seeded run.
- Generation selects the kind-2 worker-context policy: a one-shot chunk
  submits generation 0, so its one-morsel miss is private and released at
  runner exit; a prepared slot is reset before every submission, including
  its initial prime, and its generation > 0 miss uses the existing 8-entry
  name-keyed cache. Overflow still clears the whole cache, and
  `_sweep_ctx_cache()` still drops every cached mapping at idle, so a parked
  worker retains no map regions or view-x loans; a later run re-attaches.
  `_source_cache` is independent of region lifetime. Native runner policy is
  unchanged.
- A prepared streaming spec map requires a raw-buffer x and stages W slot
  regions with the first window at prepare time, W fixed from the same caps
  snapshot as the chunk ranges. Its x-free descriptor is built once and kept
  across replacements. An empty prepared handle stages nothing and latches W
  at its first non-empty staging instead. Each same-shape refill uses
  `_map_reset_swap_x` to re-arm the freed slot and replace its raw section in
  one call; a shorter chunk restages that slot under a fresh monotonic name
  and resets it before submission. The per-run window only narrows from W
  against current caps. Clean runs retain the slots but drop their own alias
  of the slot list, so a later replacement unlinks old regions even while
  collected handles remain live. Cancellation, unclean runs and replacement
  with a different wire type or length drop them. One-shot chunks keep their
  per-turn close, and list x remains one-shot only because its
  descriptor-carried slice cannot be replaced independently of the cached
  context.
