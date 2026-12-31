# `Pool.map`

Sources: `src/map.c`, `src/pymap.h`, `python/pymizu/_map.py`, and vendored `morsel.c`.
Core protocol facts are normative in `../libmizu/DESIGN.md`; update this note with behavior changes.

## Handles and planning

- `Pool.map()`, `Pool.starmap()`, and `PreparedMap.run()` stage and submit, then return `_Map` immediately.
  `collect()` blocks for a list or `_MapOutView` (`collect="view"`); `collect_async()` and `await handle` resolve one Future, but not for stream maps.
- `cancel()` sets the morsel fail-fast word, cancels outstanding tasks, and settles pending collect with `CancelledError`; GC cancels a dropped, uncollected handle. Collect once per handle.
- `map()`/`run()` `timeout=` bounds submission only: mid-submit expiry returns `TIMEOUT` without a handle. `collect(timeout=)` bounds collection.
- `_Map` run kinds are `empty` (no region/tasks), `blob` (inline chunk tasks), `region` (morsel runners), and `stream` (`_StreamWindow`/`_StreamWindowSpec` sliding windows, with `refill()` at map and `drive()` at collect).
  It holds resolved `seed`, `collect_mode`, and optional `PreparedMap` back-reference.
  Clean value collect retains the stage for O(1) re-arm; view collect transfers the region; unclean runs drop it and restage next run.
- Same-language streaming chunks carry the input's raw wire tag.
  Non-byte buffers use `_raw_accessor` over a byte-cast memoryview for typed indexing unless the decoded slice is already an ndarray.
- `pool_map` and `PreparedMap` share `_Plan` (function/spec, args, template, chunk gates), `_probe_x`, `_write_desc`, `_morsel_geometry`, and `_gather_out`.
  Both reject invalid `chunks` for empty input. `_gather_out`'s ownership-transfer flag suppresses caller unlink.
- `_seed_pair` checks seed shape; `_seed_spec`/`_seed_wire` build its bytes/spec-map i64 forms.
  `_resolve_seed`/`_resolve_collect` gate run—not plan—state at `map()`/`run()`; `_Map` carries the resolved values.

## Region and runner protocol

- Each map creates one fresh region keyed by core-owned `MIZU_MORSEL_MAGIC`/`MIZU_ABI_VERSION`.
  Vendored `morsel.c`/`mizu_morsel_*` owns header layout, CLAIM-word CAS, AIMD sizing, reset/trim, cancellation, and lost-set scan for both bindings.
- Runners are ordinary `_Pool._submit_runner` tasks with `MIZU_ENTRY_RUNNER`.
  Map-result codec tag `m` carries `_runner`'s `_pymizu._map_result(hist, vals-or-None)` and blob `_chunk`/streaming `_stream_chunk`'s `_pymizu._batch_result(batch)`, decoded to plain objects for `_collect_region`, blob `Map._collect`, and `_StreamWindow.drive`.
  `_runner_ix` inherits `_runner`'s marker; foreign unwrap keeps an R host on the `I` writer's plain pair.
- `Pool.map()` with `pymizu.call` spec `fn` always uses region; blob chunks use private frames.
  `_pymizu._map_desc_write`/`_map_desc_read` use `'I'` `list[task, x|nil]`, with the spec as nested kind-0/1 task tag.
- Cross-language runners are kind-2 task streams from submit-private `_RunnerFrame` `(name, ordinal, generation, seed)`.
  C validates ordinal/generation as uint32; `pymizu_ix_stage_runner` packs them with `mizu_ix_runner_gen_pack()`. Production Python never packs/unpacks the word. Seed is nil or `(seed, offset)` i64 pair.
- The exec hook unpacks kind 2 with `mizu_ix_runner_gen_unpack()` and calls `_map._runner_ix(name, ordinal, generation, seed)` in the worker's language.
  `_map_ctx` selects the descriptor reader by first byte.
  Source-kind specs become per-element `_source_fn` closures binding `x`, with AST split hoisted per runner.
- Spec maps accept integer seeds only; bytes have no i64 wire form. Entry enforces R's int32 cap.
  Foreign collects use `_runs_to_spans` to normalize R `(morsel start, morsel count)` histories to element spans for splice and lost-set scan.

## Frame inputs

- `_probe_frame`, `_probe_x`'s exact-type arm, maps a Frame over `n` columns.
  Only native, non-streaming maps accept Frame; spec functions, `stream=True`, and `Pool.starmap()` raise `TypeError` at entry.
  `_pymizu._frame_input(frame, inline_max)` selects:
- **Native:** Return the region-backed input or one fresh standalone MIZL region written once (`dev/design/arrow.md`).
  Private singleton probe `(_FRAME_PROBE, n)` equals no raw wire tag; raw-probe consumers must check `_is_frame_probe` before `probe[2]`.
  Region maps omit x from descriptor and `_map_stage`; the morsel region retains `MIZU_MORSEL_X_DESC` and holds only descriptor, scheduling state, and output area.
- `_submit_runners` builds `_task_frame(_frame_runner, (frame, name, ordinal, gen, seed), {})`, crossing Frame as by-name FRAMEREF (`dev/design/staging.md`).
  `_frame_runner` supplies per-call `get` to `_runner`; cached `_Ctx` has `get is None`, retaining no accessor or input-region count at idle.
  A seed offset beyond int64 crosses separately through `_frame_seed_arg`, avoiding pickle of the whole tuple including Frame.
- **Descriptor-carried:** Return `None` below the zero-copy gate, after export decline (such as complex column), or after region-creation failure.
  x becomes `_FrameCols(frame)`, probe `None`; use blob if the pickle fits, else a region whose descriptor pickle each worker context reads once. Pickle uses the Frame's numpy-free form.
- Both forms index via `_FrameCols.__getitem__`/`Frame._column(i)`: the claiming worker performs one `fcol_to_obj` per claimed element; the submitter never materializes a column.
- `Map.xframe` holds input from submit until settle/abort/cancel; `PreparedMap._x` until replacement/`close()`; runner task pins also hold it.
  Pins release at the submitter's next submit after collection or unclaimed trim cancellation; a just-claimed cancelled runner releases at the first submit after its worker frees the slot. Pool teardown releases all pins.
- Last root-Frame release unlinks a fresh input region; its name outlives collect until the next pool submit.
  A map loop retains at most one region per worker with a cancelled claim plus the current run's, not one per trimmed run.
- `_swap_x`'s exact-Frame arm precedes the raw fast path, probes once, and retargets via `_retarget`; another probe would write another input region.
  Native-to-native replacement at equal `n` retains map capsule, descriptor, and geometry while swapping `_x`; different `n`, descriptor-carried sides, or Frame/non-Frame changes restage.

## Other inputs and execution

- Descriptor-carried x missing the inline budget reuses the blob probe's descriptor pickle: `pool_map` passes `cand` to `_open_region` as region descriptor.
- A native, non-streaming exact `numpy.ndarray` missing the raw-x gate remains whole in the pickled descriptor if C-contiguous and non-object, not `list(x)`.
  Blob chunks and region contexts deserialize private copies; N-D rows are writable views of one worker-private array, not shared memory.
- Spec/streaming maps retain list fallback. Prepared descriptor replacements restage so cached contexts cannot retain the old array.
  Preparation drops its source-array reference after serialization; later runs/restages use only the descriptor.
- The raw-address pool-signal capsule is worker-local: runners call `_Pool._signals()` on their own handle, never the submitter's.
  The cancel word is fail-fast: an erroring runner sets it before ERR publish; the submitter sets it on timeout, interrupt, or death.
- The stage capsule destructor unlinks as GC backstop; `_map_close` unlinks after collect.
  Raw-x memoryviews own the context capsule through their exporter, independently of the worker context cache.
- Runner errors add in-flight element index as a fourth tuple element; ordinary `submit` errors remain 3-tuples.
  Python ranges are 0-based, half-open `[lo, hi)`; R ranges are 1-based, inclusive.
- The Python element loop is `_run_batch`, or `_map_write` with a template.
  Unseeded execution uses one try around the loop and, without args, calls `fn(get(i))` directly with the same index annotation.

## Output templates and prepared maps

- `Pool.map(template=...)` stages an n-by-m output area; `out_*` fields occupy padding, keeping the header 128 bytes.
  `pymap_write_value` writes in place, using memcpy for a matching buffer and conversion for an `m == 1` Python scalar.
- Copy collect performs one `_map_gather` memcpy into a writable bytearray.
  `collect="view"` returns a read-only `_MapOutView` exporter owning the region capsule; unlink defers to view teardown, and stage drops its reference without `_map_close`.
- Empty handles carry resolved collect mode so their zero-length owner matches.
  After view transfer, context `view_owned` makes explicit close a no-op.
- `Pool.map_prepare` stages function, args, x, template, chunks, and stream recipe once.
  `PreparedMap.run(x=, seed=, timeout=, collect=)` supplies per-run context like `mizu_map_run()` and returns its `_Map`.
- Seed rides in runner payloads, never the staged region; reseeding is free, and `seed=None` is unseeded regardless of previous runs.
- O(1) `run()` re-arm uses `_map_reset` to increment generation and restamp CLAIM.
  Runner payloads carry generation, so prior-run stragglers fail their first-call CAS. View-collected runs restage into a fresh region.

## RNG and worker context lifetime

- `Pool.map(seed=...)` provides deterministic per-element stdlib `random` streams:
  `random.seed(SHA-256(seed_bytes + (i + offset).to_bytes(8, "little")))`; `(seed, offset)` shifts every stream by `offset`.
- Spec-map `(seed, offset)` crosses as i64; workers reconstruct `str(seed).encode("ascii")`, matching native integer-seeded draws.
- Generation selects kind-2 context policy. One-shot chunks submit generation 0; their one-morsel miss is private and releases at runner exit.
- Every prepared slot resets before every submission, including initial prime.
  Generation >0 uses the existing 8-entry, name-keyed cache on a miss; overflow clears it.
  Idle `_sweep_ctx_cache()` drops all mappings, so parked workers retain no map regions or view-x loans.
  Later runs reattach. `_source_cache` is independent of region lifetime; native runners are unaffected.
- Prepared streaming spec maps require raw-buffer x and stage W slot regions with the first window at prepare time.
  W is fixed from the same caps snapshot as chunk ranges; the x-free descriptor is built once and survives replacements.
- Empty prepared handles stage nothing and latch W at first non-empty staging.
  Same-shape refill uses `_map_reset_swap_x` to re-arm a freed slot and replace its raw section in one call.
  A shorter chunk restages that slot under a fresh monotonic name and resets before submission.
- Per-run windows only narrow from W against current caps.
  Clean runs retain slots but drop their slot-list alias; later replacement unlinks old regions even with live collected handles.
  Cancellation, unclean runs, and replacement with different wire type or length drop slots.
- One-shot chunks retain per-turn close. List x remains one-shot only because its descriptor-carried slice cannot be replaced independently of cached context.
