# Staging tiers

Sources: `stage_impl` in `src/_pymizu.c`, `src/layout.c`, `src/interop.c`.
This file covers the Python binding.
Core protocol facts (wire format, parker, notify endpoints, payload tiers, the 'I'
interchange codec, retain table, zero-copy, pool mechanics, morsel protocol) are
normative in `../libmizu/DESIGN.md`.
Keep this file current in the same change that alters the behaviour it describes.

## Invariants to preserve

`CHAN_CALL` / `POOL_CALL` wrap direct expressions. Keep `zc_loan` guards on
the stack except at the documented GIL-held and cleanup sites. Single channel
send and the first zero-timeout single-submit attempt use their `*_CALL_GIL`
forms with the same in-flight bracket: `py_stage`'s GIL acquisition nests, and
a reducer can still drop the GIL, so the teardown pin stays mandatory.
`ixs_arrow_close()` closes and frees pulled Arrow state. Provenance hits hold
their acquisitions under `pv_lock` through staging and REFHELD writes.
Unregister defers mapping teardown until those hits release. Nonblocking batch
receives (`_recv_burst` and `recv_batch` at timeout zero) size the result list
to `min(requested, mizu_channel_avail)` only when availability is nonzero; an
empty probe keeps the requested capacity and still makes the core call for
arrivals and terminal verdicts. Blocking batch receives do not probe. The probe
runs under the single-consumer role guard. Pure-C release
does not take the GIL. Staged SHM_VEC roots use `mizu_stage_spill_get_zc()`
and private no-clear writers. Direct writers keep the clearing contract.
Install custom Arrow root metadata only after `mizu_arrow_validate()`.

## Tier order

Staging tier order (`stage_impl` in `src/_pymizu.c`), first match wins:
1. `None` -> NIL.
2. Exact-type `str` within the inline budget -> STR1 (UTF-8 payload,
   `MIZU_CE_UTF8` aux; lone surrogates fall through).
3. Same-language exact-type bool/int/float -> the codec's scalar rows
   written directly (`stage_scalar_fast`, ahead of the buffer probe
   and the codec's container walk; an int past int64 falls through to
   pickle). Foreign scalars route to the 'I' writer below the buffer
   tier.
4. Buffer-protocol objects: a 0-d buffer of an identity dtype (a
   numpy scalar or 0-d array), same-language only -> the codec's
   numpy row (`PYMIZU_TAG_NUMPY` 'a': wire type, scalar/0-d form,
   element bytes), read back as the exact type — never the raw tier's
   1-D length-1 array. (An older build's reader errors loudly on the tag.) Otherwise -> the core's raw-tier
   reservation (`mizu_stage_raw`, vendored `stage_raw.c`): RAWVEC
   inline, then past max(inline budget, `MIZU_ZC_FLOOR`) SHM_VEC (one
   MIZH layout write into a spill region, `mizu_stage_retain_zc`
   storing the producer-loan refcount). The channel keeps the arena
   copy below `MIZU_ZC_FLOOR_RAW` and under churn; the pool frames
   RAWSPILL as a named region. A NULL reservation falls through to
   pickle. Exact `bytearray` declines this tier on same-language handles,
   preserving its type and writability through pickle; foreign raw
   conversion is unchanged. Ahead of the reservation, a read-only buffer is checked
   for a received view re-sent whole (`stage_ref`: a `_ShmView`, or a
   numpy array whose `.base` chain ends in one over the view's exact
   bytes at its wire type — an LGL view read as int32 included): it
   crosses as REF (the region name, zero payload bytes) after
   `MIZU_ZC_FLAG_REFHELD` is OR'd into the region's flags word. A
   slice, reshape or dtype view goes by value; writable buffers never
   pay the `.base` walk.
5. An exact `Factor` (`python/pymizu/_factor.py`), ahead of the foreign
   order below: a region-backed one that is its region's root stages as
   REF (`stage_ref_factor`), on either language; any other foreign send
   takes the layout tier past the zc floor (`pymizu_stage_layout`: one
   MIZH region of the 1-based codes plus the factor blob) and the 'I'
   writer (`ixw_factor`) below it or on a decline, never the Arrow
   front-end, whose dictionary form carries no names and no region.
   Same-language sends pickle. Inside a tree a `Factor` is an attributed
   MIZH leaf, written by value even when region-backed.
6. Foreign handles (an R peer), the pinned order ahead of the codec
   and pickle: an exact `Frame` through its cached stage export into
   the core frame writer (a region past the zc floor, the core's 'I'
   frame form below it, custom root metadata included; a complex column
   keeps the binding's by-value frame emitter), then the
   Arrow front-end (`__arrow_c_array__` first, a struct pair crossing as
   a one-batch frame, then `__arrow_c_stream__` for stream-only
   producers), then the layout tiers past the zc floor
   (`pymizu_stage_layout`, `src/layout.c`): a `list[str | None]` or
   `StringVector` as one MIZS region, with the labeled string's exact
   attribute blob when present, a buffer (any strides, identity dtypes) or a
   temporal array as one MIZH region plus the attrs blob (`dim`,
   `POSIXct`, `Date`, `difftime`), a `list` / `tuple` / `dict` tree
   as one MIZL region — buffers, temporals and `Factor`s as attributed
   MIZH leaves, string lists, `StringVector`s and bare strings as MIZS leaves
   (labels included), scalars in
   the 'I' codec's wire types, and a re-sendable view element as a
   remote leaf (directory tag 33: the identifier span, REFHELD OR'd,
   the referenced column's length / attrs_size / NA claim resolved
   off the live region, gated per tree on `MIZU_CAP_MIZL_REF`, the
   node then spending its `63 + 16*n` validity-table tail). The
   value-exactness whitelist gates every tier — anything outside it
   declines to the 'I' writer's copy, whose own decline is the
   send-time DeclinedError.
7. `_TaskFrame` (the `Pool.submit` payload marker, a tuple subclass
   built only through the `_task_frame` factory) -> the structured
   frame codec (`PYMIZU_TAG_TASK`): fn by module+qualname reference
   (exact function/builtin, no `<` in the qualname, module not
   `__main__`, fresh resolution identical to the submitted object, and no
   cloudpickle by-value registration on its module or a parent) or its own
   protocol-4 pickle. The registry is queried only when cloudpickle is
   already loaded. Args/kwargs are codec
   scalars, None, one flat container level, or buffer leaves — inline
   bytes, or past the zc floor a SHM_VEC region named by a BUFREF leaf
   (at most one region leaf per frame, the stream then inline-only:
   the core's staging seam holds a single spill checkout). An exact
   `bytearray` leaf declines the frame so the whole task tuple pickles. A
   BUFREF argument arrives as a read-only view. An exact `Frame` leaf (the
   same nesting rule) past the zc floor stages as a FRAMEREF leaf
   (`PYMIZU_TAG_FRAMEREF` 'F': the region's SHM_VEC aux verbatim, then
   the name) — `pymizu_frame_stage_mizl` writes one MIZL region into
   the same single checkout (the shared `fp->ref` budget), the size
   pass gating on `frame_data_size`'s column-body lower bound
   (interop_frame.c, declared in pyframe.h); a below-floor frame,
   churn, a declined write (a complex column has no Arrow export), or
   a second region-sized leaf sends the whole tuple to pickle. The
   read arm rides `read_shm_vec` (a region-backed Frame, the
   `ctx->gone` discipline); an adopted (from_arrow) Frame needs no
   special casing. A region-backed Frame that is its region's root
   (`mizu_py_frame_loan_borrowed`; `MizuFrame.loan_root` — a frame nested in a
   received list tree shares the tree's region and never goes by name,
   here or at the top-level REF) stages by name instead: the same leaf
   with aux 0 and the region's own name (the REF read's wrap, no
   cross-check), REFHELD marked at emit. It takes no checkout, so it
   spends no `fp->ref` budget and the stream may spill; the stage pins
   the task tuple (`mizu_stage_pin`, released by `py_drop` at the
   submitter's next submit once the task is collected, or cancelled with
   no worker holding it, or at teardown) and stamps no keeperless claim,
   so the region cannot
   recycle under a name in flight.
8. `_MapResult` (the map runner result marker, a tuple subclass built
   only through the `_map_result` / `_batch_result` factories — the
   `_TaskFrame` pattern; the stage hook sits ahead of the foreign
   branch, not with the other frame checks) -> the typed map-result
   codec (`PYMIZU_TAG_MAPRES` 'm'): form 1 the morsel runner's
   (hist, vals) — the (lo, hi) pairs then one leaf per batch — form 0
   the blob / streaming chunk's one bare batch leaf. A batch of
   matching scalars crosses as a typed leaf (wire type, np form,
   shape, m, count, then the raw element bytes): exact Python
   float/int/complex (np 0) or numpy scalars (np 1, the wire type's
   canonical scalar class on read — the numpy row's discipline),
   tuples/lists of m included; anything else (a type change
   mid-batch, an int past int64, bool, str, None, an unmappable numpy
   dtype) pickles per batch. An np 1 leaf read without numpy raises a
   named MizuError (the unpickle ModuleNotFoundError's parity). On a
   foreign handle the marker unwraps to its plain form for the 'I'
   writer — a foreign submitter (an R host driving Python workers
   through a spec map) receives today's objects. An old build's
   reader errors loudly on the tag, the numpy row's discipline.
9. The compact binary codec (`MIZU_PYMIZU_CODEC_MAGIC` 0x50 'P',
   defined in the vendored `mizu_ext.h` next to mizu's own
   `MIZU_CODEC_MAGIC` 0x52 'R' — one registry for both bindings): bool,
   int64-bounded int, float, str, bytes, None, and one flat
   list/tuple/dict level of those, capped at 64 elements. Exact-type
   checks throughout, so subclasses keep their pickle semantics;
   anything else falls back.
10. The generic same-language fallback uses one protocol-5 dump, one memo and
   one buffer callback. A buffer whose `PickleBuffer.raw()` view is below
   1 KiB stays in band; a `BufferError` from `raw()` also keeps that buffer
   in band, with no reducer retry. With no exports, the plain pickle stream
   (`MIZU_PYMIZU_PICKLE_MAGIC` 0x80) rides INLINE/ARENA/SHM_RAW. Otherwise
   the exports and stream form a
   self-contained bundle (`MIZU_PYMIZU_BUNDLE_MAGIC` 0x51 'Q'):

   ```text
   u8  'Q'
   u8  form                      # zero
   u64 pickle_stream_len         # little endian
   u8  pickle_stream[pickle_stream_len]
   u64 nbuf                      # at least one
   u64 length[nbuf]
   u8  buffer_bytes[]            # packed spans in callback order
   ```

   The complete envelope uses one ordinary INLINE/ARENA/SHM_RAW reservation,
   with checked sizes and no offsets, padding, checkout, named region or
   region owner. The reader validates the table and exact span consumption
   before allocating, copies each span into a separately owned writable
   `bytearray`, and calls stock `pickle.loads(..., buffers=...)` with a
   counting iterator. Buffer underflow and unused entries after a successful
   load are corrupt; user reconstruction exceptions propagate unchanged.
   Exported bytes are copied into the carrier after the dump, so a reducer
   that mutates an earlier export during the same dump has protocol-5
   out-of-band snapshot semantics.

## Labeled strings

`StringVector` is the numpy-free Python-origin and inline carrier: a list
subclass with `names`, `dim`, `dimnames` and `axis_names`, flat column-major
values, and labels dropped by slices, copies, pickle and other rebuilds. Only
that type receives the subclass exemption; ordinary list subclasses keep
their existing behavior. Send-time validation admits exactly `{names}`,
`{dim}`, or `{dim,dimnames}`, with names lengths, non-negative int32 dim
extents and their product, per-axis dimnames lengths, and axis-names length
all checked. Values are exact `str` or `None`; unlike an ordinary list, an
empty or all-`None` `StringVector` is explicitly a character vector.

The inline writer, attributed MIZS root writer and generic MIZL string-leaf
writer share one complete `'I'` attribute-blob emitter. Every labeled
emission requires `MIZU_CAP_LABELED_STR` and declines at send without it —
never a label strip or an unlabeled layout fallback. Attributed MIZS also
requires `MIZS | ATTRS`; a labeled MIZL leaf adds those bits to the tree's
conjunction. A capable peer short of MIZS or ATTRS, a below-floor value, and
a send under churn use the labeled inline form. MIZS sizing and publication
include the attribute blob, and the MIZL leaf's `data_size` is body plus blob
with `attrs_size` recording the blob. Attributed string frame columns stay
declined; generic tree elements alone get the labeled string view home.

## Factors

`Factor` is the standalone factor carrier on both tiers: an immutable
Python class with `levels`, `ordered`, `names`, and zero-based public
`codes` (`-1` for NA). An owned one holds zero-based int32 bytes. A
region-backed one holds a private bare `_ShmView` over the region's
1-based codes and shifts lazily (`_factor_codes`). The readers
(`factor_inline`, `factor_region` in `src/interop.c`) admit exactly
`{levels, class}` or `{names, levels, class}`, range-check every code,
and reject NA or duplicate levels and a names count that is not the
element count. Frame columns keep the two-key shape.

`ixw_factor` writes `attr(intv, {[names,] levels, class})`: the vector
tag at every length, one level as the scalar string form, names always
a strv. The layout root and leaf share its emitters, so the three forms
cannot drift: `mizu_py_factor_body` writes the 1-based codes with NA
in-band, and `mizu_py_ix_factor_blob` the dict as a complete 'I' stream.
A root claims known-NA-free only when its body write saw no NA code. An
ordered factor needs `MIZU_CAP_ORDERED` and a named one
`MIZU_CAP_LABELED_FACTOR`, and a layout form also `MIZU_CAP_ATTRS`
(`mizu_py_factor_caps`). A peer short of `ATTRS` alone gets the inline
form; a missing shape bit declines at send, on the writer and on REF
alike, never a strip. The Arrow export
(`mizu_py_factor_arrow`) copies the codes and levels into blocks its
own pure-C releases free.

The core's `mizu_stage_bytes` owns INLINE/ARENA/SHM_RAW reservation;
`mizu_py_stage_reserve` adds only Python overflow/error translation, and
direct inline writes stay in place. NIL policy, exact write-count checks,
custom aux and reference-bearing headers stay binding-side. A complete
self-contained INLINE stream stamps `MIZU_AUX_F_KEEPERLESS` only after its
write; these streams commit no retain-table entry of their own, and a
by-reference leaf's zc loan rides the claim-side release machinery, not
the keeper-drop reap.

The buffer gate requests `PyBUF_ND | PyBUF_FORMAT` and verifies
C-contiguity as `strides == NULL` — never `PyBUF_C_CONTIGUOUS`, which
implies WRITABLE and would reject a read-only view echoing back. Its
dtype map (`wire_type_of`) is width-exact:
uint8/float64/int32/int64/complex128 -> RAW/REAL/INT/INT64/CPLX; int64
is a native wire tag (`MIZU_TYPE_INT64` 32, `INT64_MIN` the missing
sentinel, no per-element scan), not a conversion. The conversion pass
(`cvt_for_buffer` / the core's `mizu_cvt_for_arrow`) is foreign-only —
channels and mixed-language pool/map paths — and serves only the
non-identity dtypes (uint64 converts to INT64 exactly through
`INT64_MAX`, then warns to `MIZU_NA_INT64`; narrow ints widen; bool
byte-expands). Reads dispatch on
the first byte across the registered magics; R streams get an informative
"R payload" error. `_read_stream` exposes the stream parser for
tests.
