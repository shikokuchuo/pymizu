# Staging tiers

Sources: `stage_impl` in `src/_pymizu.c`, `src/layout.c`, `src/interop.c`, `src/tensor.c`.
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
   pay the `.base` walk. Two tensor arms sit in this tier (Tensors, below):
   ahead of the buffer negotiation, while any tensor view is live, an array
   over a view's exact bytes crosses as REF; and on a same-language handle
   an exact C-contiguous `ndarray` that `wire_type_of` declines crosses as
   MIZT with the numpy home. An exact `_TensorView` never reaches the tier:
   its own branch sits ahead of it.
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
   (`pymizu_stage_layout`, `src/layout.c`; a DLPack producer that exports
   neither a buffer nor Arrow stages as MIZT between the two, see Tensors):
   a `list[str | None]` or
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
   scalars, None, one flat container level, buffer leaves, `Frame`s or
   tensors; the forms and the verdict are under Task frames below. An exact
   `bytearray` leaf, or anything else outside that set, declines the frame so
   the whole task tuple pickles.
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
9. Same-language, an exact `torch.Tensor` -> MIZT (Tensors, below), after
   the marker frames so no other payload pays for the type compare.
10. The compact binary codec (`MIZU_PYMIZU_CODEC_MAGIC` 0x50 'P',
   defined in the vendored `mizu_ext.h` next to mizu's own
   `MIZU_CODEC_MAGIC` 0x52 'R' — one registry for both bindings): bool,
   int64-bounded int, float, str, bytes, None, and one flat
   list/tuple/dict level of those, capped at 64 elements. Exact-type
   checks throughout, so subclasses keep their pickle semantics;
   anything else falls back. The read sends scalar tags straight to
   `codec_read_scalar`, ahead of the general leaf dispatch.
   Then, for an exact list, tuple or dict that holds a tensor,
   `stage_container` (Containers of tensors, below).
11. The generic same-language fallback uses one protocol-5 dump, one memo and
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

## Tensors

`src/tensor.c` owns the tensor paths; `src/pytensor.h` is its interface.
The layout, its validators and the region stager are the core's (`tensor.c`
there, `../libmizu/DESIGN.md`).

A tensor is staged from a `mizu_py_tensor_src`: the wire descriptor, the
source bytes, and whatever keeps them alive until
`mizu_py_tensor_src_clear`.

`mizu_py_tensor_classify` is the one place that decides whether an object is
a tensor and whether it crosses by reference or by value. Each writer passes
the object kinds it accepts and keeps its own policy for a decline, which
differ on purpose:

| Writer | Accepts | On a decline |
|---|---|---|
| Top level, `stage_tensor` | a `_TensorView`; a buffer over a live view; an exact `torch.Tensor` (same language) or any producer (foreign) | pickle on a same-language handle; an error with the reason on a foreign one |
| Task frames and containers, `frame_tensor_size` | a `_TensorView`, an exact `torch.Tensor`, a buffer over a live view | the whole value pickles; an exception outside `Exception`, or a `MemoryError`, raises |
| The 'I' writer, `ixw_tensor` | a `_TensorView`, any producer, and in a task stream a buffer over a live view | the walk declines, naming the producer's own reason |
| List layouts, `leaf_tensor` | a `_TensorView`, any producer; by value only | the tree falls to the 'I' writer |

A numpy array that the raw tier declines is a tensor by its dtype, not by its
type, so the buffer paths build its source themselves
(`mizu_py_tensor_src_buffer`). Three builders fill a source.

- `src_dlpack` calls `__dlpack__()` with no arguments and
  consumes the legacy `dltensor` capsule: renamed `used_dltensor`, its
  deleter run exactly once by the clear. The device is read off the capsule,
  so there is no `__dlpack_device__` call. A versioned capsule, a non-CPU
  device, lanes other than 1, a dtype outside the MIZT table and negative
  strides have no MIZT form.
- `mizu_py_tensor_src_buffer` reads a buffer. It borrows the `Py_buffer`
  unless the caller hands it over with `mizu_py_tensor_src_adopt`.
- `src_view` reads an exact `_TensorView` and keeps its
  strides and home byte.

Compaction bound: a DLPack or buffer source whose strided span is at most its
dense bytes (compact, permuted, broadcast) is written as it is, with the
producer's strides on the wire. A larger span (a step or inner slice) is
gathered in C order, one `memcpy` per innermost contiguous run, so the bytes
copied never exceed `numel * itemsize`, and the receiver sees C-contiguous
strides. A view re-sends its span whole.

Gates:

- Same-language, `mizu_py_torch_exact`: one pointer compare against
  `torch.Tensor`, resolved from `sys.modules` and never by import. A
  subclass and every other DLPack producer keep pickle. The home byte is 1.
- Same-language numpy, home byte 2: an exact C-contiguous `ndarray` whose
  native-order dtype is in the MIZT table, on a `wire_type_of` decline.
- Foreign, `PY_TENSOR_DLPACK`: a `__dlpack__` producer with no buffer
  export and neither Arrow dunder, below the Arrow front-end. The home byte
  is 1 for an exact `torch.Tensor`, else 0.
- An exact `_TensorView`, ahead of the buffer tier on both handle kinds.

A source with no MIZT form, a `__dlpack__` that raises (torch does for
`requires_grad`) and a peer without `MIZU_CAP_MIZT` all leave a same-language
object to pickle, so nothing that pickles stops crossing. On a foreign handle
the first and last raise `DeclinedError` and the producer's own exception
propagates. A bare `_TensorView` does not pickle: its `__reduce__` raises.

Carriers (`mizu_py_tensor_stage`): past `max(inline_max, MIZU_ZC_FLOOR)` the
region, through the core's `mizu_tensor_begin`, one fill and
`mizu_stage_retain_zc`, whose status is checked. Below the gate, under churn
or on a declined checkout, the 0x14 item of an 'I' stream, written straight
into the slot payload or the `mizu_py_stage_reserve` reservation.

By reference: a region-backed `_TensorView` registers its data pointer in the
live-view table (Zero-copy views). The classifier answers by reference, and
`mizu_py_tensor_stage_ref` emits REF, when a source is a registered view's
exact bytes and geometry, whatever the home: the view, the `torch.Tensor`
`torch.from_dlpack` made, or an exact `ndarray` or `memoryview` over the
buffer export. An array subclass over the same bytes goes by value: a mask
or a label set rides the object, not the region. The identifier
is the region's name for a MIZT region and `name[i,j]` for a list-layout
leaf; the second form also needs `MIZU_CAP_MIZL`. The REF's aux carries the
home of the object that was sent (`MIZU_AUX_REF_HOME`), not the region's: 1
for a `torch.Tensor`, 2 for an `ndarray`, a `_TensorView`'s own, and 0 for a
`memoryview`, which keeps the layout's. The 0x13 ref leaf and the MIZL remote
leaf have no home field, so a tensor that crosses in either one takes the
layout's home. The 'I' writer therefore emits the 0x13 leaf only when the
sender's home is 0 or the layout's (`mizu_py_tensor_ref_keeps_home`), and
writes any other by value. A layout with home 0 differs from every sender's
home but 0, because each reader picks its own type for it. The capability
check comes before REFHELD is set. The sender's object is pinned with
`mizu_stage_pin` until consumer-done, so dropping it right after the send
cannot release the region before the receiver's own count lands.

The layout tree and the 'I' writer walk a value more than once: to size it, to
write it, and again when the first declines to the second. The walks share a
`mizu_py_tensor_walk` (`stage_interchange`, `pymizu_ix_stage_task`), which
holds each built source in walk order, so a tensor exports once and is written
from the bytes that were sized. A walk that meets another object at that place
exports afresh and drops the rest. A source that could not be held is only
exported again.

The 'I' writer (`ixw_tensor`) emits
a 0x14 leaf by value or, in a task stream, a live view's bytes as a 0x13 ref
when that keeps the sender's home.
Past the zc gate a by-value tensor is also a candidate for the task stream's
one checkout, like a buffer: the selected one is written as its own MIZT
region (`mizu_py_tensor_region_stage`) and crosses as a 0x13 ref. A buffer over
a live view that goes by value for its home is not a candidate, because the
buffer candidate's writer would make it a plain array: its bytes stay in the
stream.

The layout tree writer in `src/layout.c` writes a tensor in a foreign list,
tuple or dict as a tensor leaf (`leaf_tensor`), so the tree needs
`MIZU_CAP_MIZT`. A live view in a tree is
written by value.

## Task frames

The size pass (`frame_size`) parks every non-scalar leaf on the plan
(`frame_leaf`, in leaf order) with the object it saw, and `frame_settle`
picks the form once all of them are known. The write pass walks the same
objects: a leaf that is not the planned one abandons the stage, so a list
changed by a tensor's `__dlpack__` never publishes a mixed stream.

Both passes take a task's own args tuple and kwargs dict through the
container helpers directly (`frame_entries_size`, `frame_entries_write`, forced
inline with a constant tag), and only a nested node through the recursive
`frame_node_size` / `frame_node_write`. An empty container costs its five
header bytes and no call, so a task with no arguments stages without one.

Leaves that take no region:

- `PYMIZU_TAG_TENSORREF`: a u8 home as in the REF's aux, a u8 length and a
  live view's identifier.
- `PYMIZU_TAG_FRAMEREF` with aux 0: the name of a region whose root is the
  `Frame` (`MizuFrame.loan_root`). A `Frame` nested in a received tree or a
  shared region is not a root and goes by value.

Both set REFHELD at emit and pin the leaf objects themselves
(`frame_pins`), not the container, which the sender may change after the
send. The pin is released at consumer-done, after the reader's own count has
landed. A pinned stream makes no keeperless claim.

The other leaves (buffers, tensor sources, `Frame`s) settle into one form.
Past the gate means a data span of at least `max(inline_max, MIZU_ZC_FLOOR)`.

| Form | When | Stream |
|---|---|---|
| inline | no leaf past the gate, or churn | `PYMIZU_TAG_BUFFER` and `PYMIZU_TAG_TENSOR` leaves carry their bytes; the stream may spill |
| solo | exactly one leaf past the gate, a buffer or a `Frame`, no other fresh `Frame`, and the stream fits the slot | a `PYMIZU_TAG_BUFREF` or `PYMIZU_TAG_FRAMEREF` leaf names its own region, which stays re-sendable by name; other leaves inline |
| shared | anything else past the gate | one list-layout region (`frame_region_write`) |

The stage holds one checkout, which is why there is one region per payload.
A shared region's directory, in order:

1. The stream, as raw bytes, when it does not fit the slot beside the
   region's name.
2. Every tensor source, every fresh `Frame` and every buffer past the gate,
   in leaf order. A tensor is a tensor leaf. A `Frame` is a complete nested
   list-layout node (`pymizu_frame_node_open`, `mizu_arrow_write`) whose
   entry has no attributes of its own. A buffer must be an exact `ndarray`
   and becomes a tensor leaf with the numpy home, so it arrives writable,
   where a BUFREF argument is a read-only view.

The slot then holds the magic, `PYMIZU_TAG_REGION`, a u8 length and the
region name, then the stream. No bytes behind the name means entry 0 holds
the stream. Each region leaf is the bare tag `PYMIZU_TAG_ENTRY` and takes the
next entry. The prefix is legal only behind the magic, so a stream cannot
open a second region or name its own.

A `Frame` has no inline form, and one with a complex column no list layout; a
small `Frame` with nothing past the gate, a past-the-gate buffer of another
type (`array.array`, `memoryview`) that would have to share, a peer without
`MIZU_CAP_MIZT`, and a declined checkout all pickle the whole task.

A task's numpy scalar or 0-d array is always inline, as the codec's numpy
row. A temporal scalar pickles the task: its buffer is bytes, not the value.

The reader (`codec_reader`) opens the region once and wraps every entry under
one loan, and rejects a stream that leaves entries unread. The region lives
until the last view of any entry is gone: a worker that keeps one small
tensor from a task keeps the whole region.

## Containers of tensors

`stage_container` writes a list, tuple or dict that holds at least one exact
`torch.Tensor` with the task frame's plan, forms and leaf tags. Its stream is
the container itself, with no task tag, read by the codec's own container
reader. It runs only once the codec has declined: the codec takes no tensor,
so a container it takes never pays for the probe (`container_has_tensor`),
which is one lookup when torch is not loaded and one type compare per element
otherwise. It needs the peer's `MIZU_CAP_MIZT`.

What was once pickled keeps its type, so the grammar is narrower than a
task's where a task converts:

- Up to `PYMIZU_FRAME_LEVELS` levels, each at most `PYMIZU_CODEC_CAP`
  elements. Dict keys are any codec scalar.
- Leaves are codec scalars, tensors, `Frame`s and exact C-contiguous
  `ndarray`s. Any other buffer pickles the container.
- Every array arrives writable: a sole large one takes the shared form, never
  a BUFREF. A 0-d array is a tensor leaf, which keeps its rank.
- A container met twice pickles, under the codec's own alias rule
  (`codec_seen`).

Each by-value occurrence is written on its own: a tensor met twice, or two
views of one torch storage, arrive as independent tensors, as in a task's
arguments. Pickle would keep them sharing. Occurrences that go by reference
(`PYMIZU_TAG_TENSORREF`: the exact bytes and geometry of one live region) name
the same region, so they arrive sharing it with each other and with the
sender. A slice or reshape of a received tensor is by value.

Anything outside the grammar, such as a tensor that requires grad, a tensor
subclass, a device tensor or an arbitrary object, pickles the whole
container.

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
