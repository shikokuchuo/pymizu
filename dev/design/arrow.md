# Arrow frame paths

Sources: `src/interop.c`, `src/interop_frame.c`, `src/shmframe.c`, and the vendored core's `arrow.c`.
This file covers the Python binding.
Core protocol facts (wire format, parker, notify endpoints, payload tiers, the 'I'
interchange codec, retain table, zero-copy, pool mechanics, morsel protocol) are
normative in `../libmizu/DESIGN.md`.
Keep this file current in the same change that alters the behaviour it describes.

## Frame writer

The Arrow → MIZL frame writer is the vendored core's `arrow.c`
(`mizu_arrow_open` / `_open_vector` / `_remote` / `_root_blob` / `_tz` /
`_stage`, the `mizu_cvt_*` kernels): pymizu keeps only the stream pull
(`ixs_pull`),
the tier-attempt predicate, the provenance registry and the REF
emits. Both frame paths — the foreign `__arrow_c_stream__` front-end
and the same-language exact-`Frame` branch — classify/vet through
`mizu_arrow_open`; the non-struct `single` path wraps itself as a
one-column `+s` struct and opens through `mizu_arrow_open_vector`, which
leaves off the frame's automatic-row.names bound. The core's
`mizu_arrow` borrows the ArrowArray structs AND the `batches` pointer
array — both must outlive the handle until `mizu_arrow_close`
(`ixs_arrow_open`'s keep out-params). The capability conjunction and
churn check live in the core stage; same-language callers pass the
real caps word (a pool worker's `hctx->peer_caps` is 0 — `stage_impl`
maps same-language + 0 to `MIZU_PY_CAPS`). The plans copy back out
for the kept emitters/builder (`mizu_arrow_col_info` per column — kind / row /
str_form only; the column bodies and dicts are the core's per-column
writers `mizu_arrow_col_body` / `_col_blob` over the open handle, and
the dict levels are read off batch 0's borrowed dictionary — the
from_arrow path packs its own where a build needs them).
- `Frame.from_arrow` has no peer, so it opens with `MIZU_CAP_ORDERED` alone:
  an ordered dictionary column builds an ordered `FCOL_DICT`, while the
  nanosecond-timestamp and uint64 verbatim verdicts, which read the same
  word, stay off. A later send gates the ordering on the real peer's word.
- A date64 column (`tdm`) validates every valid lane as whole-day milliseconds
  at the core open, then writes the existing REAL-days Date form. pymizu keeps
  it as `FCOL_DATE64` (owned or adopted i64 milliseconds, `MIZU_NA_INT64`
  null), preserving exact Arrow export and pickle; R Date reads outside the
  ordinary i32-day range promote to it with checked day-to-millisecond
  conversion. Non-midnight valid lanes decline; null payloads are ignored.

## Standalone map input

`_pymizu._frame_input(frame, inline_max)` gives `Pool.map` a region-backed
root Frame for a Frame source (`dev/design/map.md`):

- A region-backed root Frame (`frame_named_shm`) returns itself, retained.
  Nothing is written, and its remote holds and counted loans are untouched.
- A copy-backed Frame goes through `pymizu_frame_write_standalone`
  (`src/interop.c`): the cached same-language export, `ixs_mizl_open` (the
  open and overrides shared with `ixs_run_frame_mizl`), the zero-copy gate
  on `mizu_arrow_size`, `mizu_shm_create`, and one `mizu_arrow_write`, the
  core's caller-area writer. No handle, stage callback or spill checkout is
  involved, and the export-provenance registry is not consulted: the region
  holds local leaves only, so the source Frame, its Arrow producer and any
  export can be released once the call returns.
- The write clears the region's zc band, so the producer loan is stored
  after it (`mizu_py_frame_creator_begin`). `_frame_input` then opens the
  ordinary counted view by name, wraps the root Frame, and hands it the
  creator mapping (`mizu_py_frame_creator_adopt`) before the name leaves
  the function.
- That root Frame is the region's sole unlinking owner: `Frame_dealloc`
  drops the root loan, then `mizu_py_frame_creator_end` drops the producer
  loan and closes the creator mapping with unlink. Worker-side wraps and
  column views are ordinary counted consumers and never carry a creator.
  A forked child's dealloc skips the creator (`creator_pid`).
- Below the gate, on an export decline (a complex column) or a failed
  create the helper returns None and nothing was created. Past the create,
  a failure is an error, not a decline: the creator ends before it raises.
- `_frame_inputs_live()` counts the creator mappings this process still
  owns, and `_frame_debug()` reports a root Frame's region name, zc words,
  creator ownership and remote-hold count; `_region_zc(name)` reads a named
  region's zc words without a counted add. All three are test surface.

`Frame._column(i)` is the per-column `to_dict()` form (`fcol_to_obj` on one
column), the map's element accessor.

## Pickle form

`Frame.__reduce__` returns `_frame_rebuild` and the state
`(names, columns, row_names)`, one `(kind, payload[, aux...])` tuple per
column (`Frame_reduce` and `frame_rebuild` in `src/interop_frame.c`). The
state needs no numpy on either end, and each column picks its payload form
on its own.

- A numeric column (`g`, `i`, `l`, `C`, `Z`, `b`, `D`, `M`, `t`, `T`) is one
  `bytes` of its lanes in the in-memory little-endian layout. A null is the
  kind's sentinel: `MIZU_NA_REAL_R_BITS` (both parts of a complex),
  `MIZU_NA_INT32` or `MIZU_NA_INT64`. A valid lane is verbatim, NaN payloads
  included. A logical holds only 0, 1 or the sentinel. Raw uint8 has no null
  form: a raw column with bitmap nulls does not pickle.
- A uint64 column (`L`) has no sentinel. It is the same `bytes`, or the pair
  `(values, validity)` when it has nulls: the bitmap is `(n + 7) / 8` bytes
  with clear padding bits, and the value lanes at nulls are zero.
- Integer row names are `bytes` of `nrow * 4`. String row names are a list
  and automatic ones `None`.
- A date64 column (`M`) holds whole-day int64 milliseconds with
  `MIZU_NA_INT64` nulls. Packed and legacy-list rebuilds validate every
  non-null lane's day divisibility.
- A string (`s`) is `(offsets, data, validity)`: int32 offsets into compacted
  UTF-8 `data`, with `validity` either `None` or a bitmap when nulls exist. Every
  null has a zero-length span, so all `data` belongs to valid strings and must
  be UTF-8; offsets must be nondecreasing, end at the data length and fall on
  character boundaries. A region column's int64 offsets narrow only after its
  compacted data length fits int32. Emit decode-checks every valid source span,
  preserving `UnicodeDecodeError` from dumps for invalid adopted UTF-8.
- A factor (`d`) is `bytes` of 0-based int32 codes, with `MIZU_NA_INT32` for
  NA. Levels stay a list of `str` in the existing aux position, followed by
  the optional ordered mark. Region 1-based codes normalize only after the
  sentinel check and range validation.
- On emit a column's bitmap, where it has one, decides its nulls: an adopted
  column's values at null slots and its bitmap's padding are unspecified.
  The fills, string compaction, logical normalization and padding clear are
  made in the copy, never in the Frame. String validity comes from scanning
  the bitmap itself, not a region's possibly uncomputed null count.
- The rebuild checks each packed column tuple's arity and validates a payload
  in full (component types, whole lanes, the row count the first column set,
  logical values and factor codes, string geometry and UTF-8 boundaries, and
  every bitmap's length and padding) before it allocates, then copies into
  the column's own storage: the Frame keeps no payload object. A malformed
  state raises the `ValueError` "malformed frame rebuild state". An all-valid
  supplied bitmap is dropped and the column marked `known_free`.
- String data and factor-level bytes use checked int32 accumulation in both
  the list and packed paths. Data beyond that owned layout raises an
  `OverflowError` naming the int32 limit instead of narrowing an offset.
- A list payload of any kind, the only form earlier versions wrote, still
  rebuilds. An earlier version rejects a state that holds a packed payload
  as malformed.

## Provenance registry

The provenance registry (`src/shmframe.c`): an outgoing frame whose
columns all match one registered export stages as the region's REF; per column, a matched column crosses as a remote leaf
(MIZL directory tag 33) — registered through
`mizu_arrow_remote`, gated per frame on `MIZU_CAP_MIZL_REF` (bit 4; a
peer short of it gets full layout leaves). The reader's frame path
(`tree_column_remote` in interop.c) resolves a remote column onto the
column block's holds, deduped by region name — one fresh mapping plus
counted loan per distinct referenced region, released pure-C in
`frame_cols_decref` (interop_frame.c; the GIL-free export discipline),
the fcol's `hold` borrowing; the
generic tree
walk resolves through `mizu_py_view_resolve_checked_depth`. Both
remote-leaf decode sites (`tree_column_remote` and `tree_walk`'s REF
branch) bound the identifier span explicitly ahead of the stack copy:
the 255-byte `MIZU_REF_ID_MAX` cap is stable public wire surface in
`mizu.h`, not an ext-tier limit that can change independently.

## Arrow interop

Arrow interop: `Channel.send` accepts any `__arrow_c_array__` producer
(pyarrow, polars, duckdb; the core's `mizu_cvt_for_arrow` pass). Arrow
nulls become R missing values. A received zero-copy view exports to an Arrow consumer
through its own `__arrow_c_array__` (`pa.array(view)`,
`pl.from_arrow(view)`); the export release callback is pure C, callable
from any thread. Without numpy, a received view is the view object
itself — `memoryview(view)` and `pa.array(view)` both work.
