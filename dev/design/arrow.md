# Arrow frame paths

Sources: `src/interop.c`, `src/interop_frame.c`, `src/shmframe.c`, and vendored core `arrow.c`. Core: `../libmizu/DESIGN.md`.

## Frame writer

- Core `arrow.c` owns Arrow → MIZL writing (`mizu_arrow_open`, `_open_vector`, `_remote`, `_root_blob`, `_tz`, `_stage`, `mizu_cvt_*`); pymizu owns stream pull `ixs_pull`, the tier-attempt predicate, export provenance, and REF emits.
- Foreign `__arrow_c_stream__` and same-language exact-`Frame` paths classify/vet through `mizu_arrow_open`; non-struct `single` uses `mizu_arrow_open_vector` on a one-column `+s` wrapper, without the automatic-row.names bound.
- ArrowArray structs and the `batches` pointer array borrowed by `mizu_arrow` must outlive `mizu_arrow_close`; `ixs_arrow_open` keeps both through out-params.
- Core staging conjoins capabilities and checks churn. Same-language callers supply real capabilities; `stage_impl` maps same-language `hctx->peer_caps == 0` (pool workers) to `MIZU_PY_CAPS`.
- Emitters/builder copy plans from the open handle: `mizu_arrow_col_info` returns only `kind`, `row`, and `str_form`; core `mizu_arrow_col_body` / `_col_blob` writes bodies and dictionaries. Levels come from batch 0's borrowed dictionary; `from_arrow` packs its own when building.
- Peerless `Frame.from_arrow` opens with `MIZU_CAP_ORDERED` only: ordered dictionaries build ordered `FCOL_DICT`, while nanosecond-timestamp and uint64 verbatim verdicts stay off. Sends re-gate ordering on peer capabilities.
- Date64 (`tdm`) open validates every valid lane as whole-day milliseconds and writes REAL-days Date; non-midnight valid lanes decline and null payloads are ignored. `FCOL_DATE64` owns or adopts int64 milliseconds with `MIZU_NA_INT64` nulls for exact Arrow export and pickle. R Dates outside int32 days promote to it with checked day-to-millisecond conversion.

## Standalone map input

`_pymizu._frame_input(frame, inline_max)` gives `Pool.map` a region-backed root Frame for a Frame source (`map.md`).

- A region-backed root (`frame_named_shm`) returns itself retained, writing nothing and leaving remote holds and counted loans untouched.
- Copy-backed Frames use `pymizu_frame_write_standalone`: cached same-language export, `ixs_mizl_open` (open/overrides shared with `ixs_run_frame_mizl`), `mizu_arrow_size` zero-copy gate, `mizu_shm_create`, then one caller-area `mizu_arrow_write`. No handle, stage callback, spill checkout, or provenance lookup is involved; local leaves only let the source Frame, Arrow producer, and export be released on return.
- The write clears the region's zc band before `mizu_py_frame_creator_begin` stores the producer loan. `_frame_input` opens the counted view by name, wraps the root Frame, and adopts the creator mapping with `mizu_py_frame_creator_adopt` before the name leaves scope.
- The root Frame solely unlinks the region: `Frame_dealloc` drops the root loan, then `mizu_py_frame_creator_end` drops the producer loan and closes the creator mapping with unlink. Worker wraps and column views are counted consumers without creators; forked-child dealloc skips the creator via `creator_pid`.
- Below the gate, on export decline (complex column), or failed creation, the helper returns `None` with nothing created. Later failures raise after ending the creator, never decline.
- Test surfaces: `_frame_inputs_live()` counts process-owned creator mappings; `_frame_debug()` reports root region name, zc words, creator ownership, and remote holds; `_region_zc(name)` reads zc words without a counted add.

`Frame._column(i)`, the map element accessor, is `fcol_to_obj` on one column, equivalent to per-column `to_dict()`.

## Pickle form

`Frame.__reduce__` returns `_frame_rebuild` with `(names, columns, row_names)`; each column is `(kind, payload[, aux...])` (`Frame_reduce`, `frame_rebuild`). No NumPy at either end; columns choose forms independently.

- Numeric columns (`g`, `i`, `l`, `C`, `Z`, `b`, `D`, `M`, `t`, `T`) pack lanes as in-memory little-endian `bytes`. Nulls use `MIZU_NA_REAL_R_BITS` (both complex parts), `MIZU_NA_INT32`, or `MIZU_NA_INT64`; valid lanes are verbatim, including NaN payloads. Logical lanes are only 0, 1, or sentinel. Raw uint8 has no null form, so raw columns with bitmap nulls do not pickle.
- Uint64 (`L`) has no sentinel: it packs `bytes`, or `(values, validity)` with nulls. The bitmap is `(n + 7) / 8` bytes with clear padding; null value lanes are zero.
- Integer row names are `nrow * 4` bytes, string row names a list, and automatic row names `None`.
- Date64 (`M`) packs whole-day int64 milliseconds and `MIZU_NA_INT64` nulls; packed and list rebuilds validate day divisibility of every non-null lane.
- Strings (`s`) are `(offsets, data, validity)`: int32 offsets into compacted UTF-8 `data`, with `validity` `None` or a bitmap. Null spans are zero-length; all data belongs to valid strings and must be UTF-8. Offsets are nondecreasing, end at data length, and fall on character boundaries. Region int64 offsets narrow only after compacted data fits int32; emission decode-checks every valid source span. Pickle dumps preserve `UnicodeDecodeError` for invalid adopted UTF-8.
- Factors (`d`) pack 0-based int32 codes with `MIZU_NA_INT32` NA; aux contains level `str` list then optional ordered mark. Region 1-based codes normalize only after sentinel and range validation.
- On emission, a present bitmap determines nulls. Adopted null values and bitmap padding are unspecified; copying, not the Frame, fills, compacts strings, normalizes logicals, and clears padding. String validity scans the bitmap, not a region's possibly uncomputed null count.
- Rebuild checks tuple arity and validates component types, whole lanes, first-column row count, logical values and factor codes, string geometry and UTF-8 boundaries, and bitmap lengths and padding before allocation. It copies into owned storage, retaining no payload object. Malformed state raises `ValueError("malformed frame rebuild state")`. An all-valid supplied bitmap is dropped and the column marked `known_free`.
- String data and factor-level bytes use checked int32 accumulation in list and packed paths; overflow raises `OverflowError` naming the int32 limit rather than narrowing an offset.
- Rebuild accepts list payloads of every kind and packed payloads; a list-only reader rejects packed state as malformed.

## Provenance registry

An outgoing frame whose columns all match one registered export stages as the region's REF. Each column crosses as a remote leaf (MIZL directory tag 33), registered through `mizu_arrow_remote` and gated per frame on `MIZU_CAP_MIZL_REF` (bit 4); peers without it receive full layout leaves.

`tree_column_remote` resolves each remote column onto column-block holds deduplicated by region name: one fresh mapping and counted loan per distinct region. `frame_cols_decref` releases them in pure C under the GIL-free export discipline; the fcol's `hold` is borrowed. The generic tree walk uses `mizu_py_view_resolve_checked_depth`.

Both REF decode sites (`tree_column_remote`, `tree_walk`) bound the identifier span before stack copy. The 255-byte `MIZU_REF_ID_MAX` cap is stable public wire surface in `mizu.h`, not an independently changeable ext-tier limit.

## Arrow interop

`Channel.send` accepts any `__arrow_c_array__` producer, including pyarrow, polars, and duckdb, through `mizu_cvt_for_arrow`; Arrow nulls become R missing values.

A received zero-copy view exports through `__arrow_c_array__` to consumers such as `pa.array(view)` and `pl.from_arrow(view)`. Its pure-C release callback is callable from any thread. Without NumPy, receive returns the view itself; both `memoryview(view)` and `pa.array(view)` work.
