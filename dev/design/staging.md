# Staging tiers

Sources: `stage_impl` (`src/_pymizu.c`), `src/layout.c`, `src/interop.c`,
`src/tensor.c`. `../libmizu/DESIGN.md` is normative for wire format, parker,
notify endpoints, payload tiers, 'I' codec, retain table, zero-copy, pool
mechanics, morsel protocol. Update on behavior changes.

## Cross-tier invariants

- `CHAN_CALL`/`POOL_CALL` wrap direct expressions. `zc_loan` guards stay on stack
  except at documented GIL-held/cleanup sites.
- Single channel send/first zero-timeout single-submit: `*_CALL_GIL`, same
  in-flight bracket. `py_stage` nests GIL acquisition; reducers can drop it;
  teardown pin mandatory.
- `ixs_arrow_close()` closes/frees pulled Arrow state. Custom Arrow root metadata
  follows `mizu_arrow_validate()`.
- Provenance hits hold acquisitions under `pv_lock` through staging/REFHELD writes;
  unregister defers mapping teardown until release.
- Nonblocking batch receives (`_recv_burst`/`recv_batch`, timeout zero) probe under
  single-consumer role guard. Nonzero `mizu_channel_avail`: result capacity
  `min(requested, mizu_channel_avail)`; zero: requested capacity, still call core
  for arrivals/terminal verdicts. Blocking batch receives do not probe.
- Pure-C release does not acquire GIL.
- Staged SHM_VEC roots use `mizu_stage_spill_get_zc()`/private no-clear writers;
  direct writers retain clearing.
- `mizu_stage_bytes` owns INLINE/ARENA/SHM_RAW reservation;
  `mizu_py_stage_reserve` adds only Python overflow/error translation. Direct
  inline writes stay in place. NIL policy, exact write counts, custom aux,
  reference-bearing headers stay binding-side.
- Complete self-contained INLINE streams stamp `MIZU_AUX_F_KEEPERLESS` after
  writing, commit no retain-table entry. By-reference leaf zc loans use claim-side
  release, not keeper-drop reap.

## Tier order

`stage_impl`: first match wins.

1. **None:** NIL.
2. **Inline strings:** exact `str` within inline budget → STR1, UTF-8, aux
   `MIZU_CE_UTF8`; lone surrogates fall through.
3. **Scalars:** same-lang exact bool/int/float → `stage_scalar_fast` codec
   scalar row before buffer probe/container walk. Int outside int64 → pickle.
   Foreign scalars use 'I' after the buffer tier.
4. **Buffers, raw values, array references:**
   - Same-lang 0-d identity-dtype buffer (numpy scalar/0-d array) →
     `PYMIZU_TAG_NUMPY` 'a': wire type, scalar/0-d form, element bytes. Read
     returns exact type, not raw tier's 1-D length-1 array; readers without the
     tag raise.
   - Other buffers use core `mizu_stage_raw` (vendored `stage_raw.c`): RAWVEC
     inline; past `max(inline budget, MIZU_ZC_FLOOR)`, SHM_VEC as one MIZH layout
     write to a spill region, producer-loan refcount in `mizu_stage_retain_zc`.
     Channels retain arena copy below `MIZU_ZC_FLOOR_RAW` and under churn; pools
     frame RAWSPILL as a named region. NULL reservation → pickle.
   - Same-lang exact `bytearray` declines, preserving type/writability through
     pickle; foreign raw conversion is unchanged.
   - Before raw reservation, `stage_ref` checks only read-only buffers for whole
     received-view re-send: `_ShmView`, or numpy array whose `.base` chain ends in
     one, covering exact bytes at its wire type (including LGL as int32). Match →
     REF (region name, zero payload) after ORing `MIZU_ZC_FLAG_REFHELD` into region
     flags. Slice/reshape/dtype view → value; writable buffers skip `.base` walk.
   - Before buffer negotiation, array over live tensor view's exact bytes → REF.
     Same-lang qualifying `ndarray` → MIZT with numpy home (tensor gates).
     Exact `_TensorView` has an earlier branch.
5. **Factors:** exact `Factor` (`python/pymizu/_factor.py`) precedes foreign tiers.
   Region-backed root → REF via `stage_ref_factor`, either language. Other foreign
   sends past zc floor → `pymizu_stage_layout` (MIZH: 1-based codes + factor blob);
   below floor/layout decline → `ixw_factor`. Never Arrow: dictionary lacks names
   and region. Same-lang → pickle. Tree `Factor`, even region-backed →
   attributed MIZH value leaf.
6. **Foreign handles (R peers), before codec/pickle:**
   1. Exact `Frame`: cached stage export + core frame writer; region past zc floor,
      core 'I' frame form below; custom root metadata included. Complex columns
      retain binding's by-value frame emitter.
   2. Arrow: `__arrow_c_array__` first, struct pair as one-batch frame; stream-only
      producers then `__arrow_c_stream__`.
   3. DLPack producer exporting neither buffer nor Arrow → MIZT (see Tensors).
   4. Past zc floor, `pymizu_stage_layout` (`src/layout.c`):
      - `list[str | None]`/`StringVector` → one MIZS region plus exact attribute
        blob when labeled.
      - Any-strided identity-dtype buffer or temporal array → one MIZH region plus
        attrs blob (`dim`, `POSIXct`, `Date`, `difftime`).
      - `list`/`tuple`/`dict` tree → one MIZL region: buffers/temporals/`Factor`s
        as attributed MIZH leaves; string lists/`StringVector`s/bare strings as
        labeled MIZS leaves; scalars as 'I' wire types.
      - Re-sendable view element → remote leaf, directory tag 33, identifier span,
        REFHELD OR'd. Resolve referenced column length/`attrs_size`/NA claim from
        live region. Gate tree on `MIZU_CAP_MIZL_REF`; node spends `63 + 16*n`
        validity-table tail.
   Value-exactness whitelist gates every foreign tier; outside values use 'I' copy,
   whose decline raises `DeclinedError` on send.
7. **Task frames:** `_TaskFrame`, `Pool.submit` marker, is a tuple subclass built
   only by `_task_frame`; tag `PYMIZU_TAG_TASK`.
   - Module+qualname function reference requires exact function/builtin, no `<` in
     qualname, module not `__main__`, identical fresh resolution, and no cloudpickle
     by-value registration on module/parent. Otherwise function uses protocol-4
     pickle. Query registry only if cloudpickle is already loaded.
   - Args/kwargs: codec scalars, None, one flat container level, buffer leaves,
     `Frame`s, tensors; forms/verdicts under Task frames. Exact `bytearray` leaf or
     any other value declines frame → whole task tuple pickles.
8. **Map results:** `_MapResult`, tuple subclass built only by
   `_map_result`/`_batch_result`; tag `PYMIZU_TAG_MAPRES` 'm'. Hook precedes foreign
   branch, not other frame checks.
   - Form 1 morsel runner `(hist, vals)`: `(lo, hi)` pairs then one leaf/batch.
     Form 0 blob/streaming chunk: one bare batch leaf.
   - Matching-scalar batch typed leaf: wire type, np form, shape, m, count, raw
     elements. Exact Python float/int/complex → np 0; numpy scalars → np 1, read as
     wire type's canonical scalar class like numpy row. Tuples/lists of m included.
   - Other batches pickle independently, including mid-batch type change, int
     outside int64, bool, str, None, unmappable numpy dtype. Reading np 1 without
     numpy → named `MizuError`, matching unpickle `ModuleNotFoundError`; readers
     without the tag raise.
   - Foreign handles unwrap marker to plain form for 'I'; foreign submitters receive
     unwrapped objects.
9. **Torch tensors:** same-lang exact `torch.Tensor` → MIZT (see Tensors).
   Follows marker frames so other payloads skip type compare.
10. **Compact binary codec and tensor containers:**
    `MIZU_PYMIZU_CODEC_MAGIC` 0x50 'P', beside `MIZU_CODEC_MAGIC` 0x52 'R' in
    vendored `mizu_ext.h`; bindings share one registry.
    - Admits exact bool, int64-bounded int, float, str, bytes, None, and one flat
      list/tuple/dict level of these, maximum 64 elements/container. Exact-type
      checks preserve subclass pickle semantics; other values fall back.
    - Scalar read tags go directly to `codec_read_scalar` before general leaf
      dispatch. Codec-declined exact list/tuple/dict containing tensor →
      `stage_container` (see Containers of tensors).
11. **Generic same-lang pickle:** one protocol-5 dump/memo/buffer callback.
    `PickleBuffer.raw()` view below 1 KiB stays in band; `BufferError` from `raw()`
    also keeps buffer in band without retrying reducer.
    - No exports: plain stream, `MIZU_PYMIZU_PICKLE_MAGIC` 0x80,
      INLINE/ARENA/SHM_RAW.
    - Exports: self-contained stream+buffer bundle, `MIZU_PYMIZU_BUNDLE_MAGIC`
      0x51 'Q':

      ```text
      u8  'Q'
      u8  form # zero
      u64 pickle_stream_len # little endian
      u8  pickle_stream[pickle_stream_len]
      u64 nbuf # at least one
      u64 length[nbuf]
      u8  buffer_bytes[] # packed spans in callback order
      ```

      One ordinary INLINE/ARENA/SHM_RAW reservation with checked sizes; no offsets,
      padding, checkout, named region, or region owner.
    - Before allocation, reader validates table and exact span consumption, copies
      spans into separately owned writable `bytearray`s, calls stock
      `pickle.loads(..., buffers=...)` with counting iterator. Buffer underflow or
      unused entries after successful load are corrupt; reconstruction exceptions
      propagate unchanged.
    - Exported bytes copy into carrier after dump. Reducer mutation of an earlier
      export during that dump retains protocol-5 out-of-band snapshot semantics.

## Tensors

`src/tensor.c` owns paths, `src/pytensor.h` interface; core `tensor.c` owns layout,
validators, region stager. `mizu_py_tensor_src` holds wire descriptor, source bytes,
and state keeping them alive until `mizu_py_tensor_src_clear`.

### Classification and writers

`mizu_py_tensor_classify` alone decides tensor identity and reference/value.

| Writer | Accepts | On decline |
|---|---|---|
| Top level, `stage_tensor` | `_TensorView`; buffer over live view; same-lang exact `torch.Tensor`; any foreign producer | Same language: pickle. Foreign: raise with reason. |
| Tasks/containers, `frame_tensor_size` | `_TensorView`, exact `torch.Tensor`, buffer over live view | Pickle whole value. Exceptions outside `Exception`, and `MemoryError`, raise. |
| 'I', `ixw_tensor` | `_TensorView`, any producer, and task-stream buffer over live view | Decline walk, name producer's reason. |
| List layouts, `leaf_tensor` | `_TensorView` or any producer, value only | Tree falls back to 'I'. |

Raw-declined numpy array is tensor by dtype, not type; buffer paths build source
with `mizu_py_tensor_src_buffer`.

### Sources and compaction

- `src_dlpack`: call `__dlpack__()` without arguments, consume legacy `dltensor`,
  rename capsule `used_dltensor`; clear runs deleter exactly once. Read device from
  capsule without `__dlpack_device__`. Versioned capsule, non-CPU device, lanes != 1,
  dtype outside MIZT table, or negative strides → no MIZT form.
- `mizu_py_tensor_src_buffer` reads buffer and borrows `Py_buffer`;
  `mizu_py_tensor_src_adopt` transfers ownership. `src_view` reads exact
  `_TensorView`, retaining strides/home byte.
- DLPack/buffer strided span <= dense bytes: write unchanged with producer strides.
  Larger span: gather C order, one `memcpy` per innermost contiguous run; copy at
  most `numel * itemsize` bytes, receiver sees C-contiguous strides. View re-sends
  whole span.

### Gates and fallbacks

- Same-lang torch: `mizu_py_torch_exact`, one pointer compare against
  `torch.Tensor` resolved from `sys.modules` without import. Subclasses/other DLPack
  producers pickle; home 1.
- Same-lang numpy: home 2; requires exact C-contiguous `ndarray`, native-order
  dtype in MIZT table, `wire_type_of` decline.
- Foreign `PY_TENSOR_DLPACK`: follows Arrow; requires `__dlpack__`, no buffer export
  or Arrow dunder. Home 1 for exact `torch.Tensor`, else 0.
- Same-lang no MIZT form, raising `__dlpack__`, or no peer `MIZU_CAP_MIZT` →
  pickle. Torch raises for `requires_grad`.
- Foreign no MIZT form or no peer `MIZU_CAP_MIZT` → `DeclinedError`; producer
  `__dlpack__` exception propagates.
- Bare `_TensorView` cannot pickle; `__reduce__` raises.

### Carriers, references, and lifetime

`mizu_py_tensor_stage` past `max(inline_max, MIZU_ZC_FLOOR)` → core
`mizu_tensor_begin`, one fill, `mizu_stage_retain_zc` (check status). Below gate,
under churn, or after declined checkout → write 'I' 0x14 item directly to slot
payload or `mizu_py_stage_reserve` reservation.

Region-backed `_TensorView` registers its data pointer in live-view table (see
Zero-copy views). Exact byte/geometry match → REF regardless of home: view itself,
`torch.from_dlpack` tensor, exact `ndarray`/`memoryview` over buffer export. Array
subclass over those bytes → value: mask/labels belong to object, not region.

`mizu_py_tensor_stage_ref` emits REF: MIZT region name, or `name[i,j]` for list-layout
leaf (also `MIZU_CAP_MIZL`). REF aux `MIZU_AUX_REF_HOME` is sent object's home, not
region's: 1 `torch.Tensor`; 2 `ndarray`; `_TensorView`'s own; 0 `memoryview`
(retains layout home).

0x13 ref and MIZL remote leaves have no home field; tensor takes layout home.
`ixw_tensor` emits 0x13 only if `mizu_py_tensor_ref_keeps_home` accepts sender home
0 or equal to layout home; otherwise value. Layout home 0 differs from every nonzero
sender home because each reader chooses its type.

Check capability before REFHELD. Pin sender object with `mizu_stage_pin` until
consumer-done, preventing sender drop from releasing region before receiver count
lands.

### Walk reuse and 'I'/layout forms

Layout tree/'I' walks size, write, then retry in the second writer after decline.
`stage_interchange`/`pymizu_ix_stage_task` share `mizu_py_tensor_walk`: sources held
in walk order, each tensor exported once and written from sized bytes. Changed object
at a position → export afresh, release remaining sources; unholdable source → only
it exports again.

- `ixw_tensor`: 0x14 by value; task-stream live-view bytes → 0x13 only under home
  rule above.
- Past zc gate, by-value tensor can use task stream's one checkout like buffer.
  `mizu_py_tensor_region_stage` writes selected tensor as own MIZT region → 0x13 ref.
- Live-view buffer going by value for home is not checkout candidate: writer would
  make plain array; bytes stay in stream.
- `src/layout.c` uses `leaf_tensor` in foreign list/tuple/dict trees. Tree requires
  `MIZU_CAP_MIZT`; live views in trees go by value.

## Task frames

### Plan and object stability

`frame_size` parks non-scalar leaves as `frame_leaf`s in leaf order with observed
objects; `frame_settle` selects form. Writing walks the same objects; any difference
abandons stage, so tensor `__dlpack__` changing a list cannot publish a mixed stream.

Both passes process task args/kwargs directly through
`frame_entries_size`/`frame_entries_write`, forced inline with constant tag; only
nested nodes recurse through `frame_node_size`/`frame_node_write`. Empty container:
five header bytes, no call; no-argument task: no call.

### Reference-only leaves

- `PYMIZU_TAG_TENSORREF`: u8 home matching REF aux, u8 length, live-view identifier.
- `PYMIZU_TAG_FRAMEREF`, aux 0: names region rooted at `Frame`
  (`MizuFrame.loan_root`). `Frame` nested in received tree/shared region is not root
  → value.

Both set REFHELD at emit and pin leaf objects, not containers, in `frame_pins`;
sender can change container after send. Release at consumer-done after reader count
lands. Pinned stream makes no keeperless claim.

### Forms and shared region

For remaining buffers/tensor sources/`Frame`s, past gate = data span at least
`max(inline_max, MIZU_ZC_FLOOR)`.

| Form | Condition | Stream and regions |
|---|---|---|
| inline | No leaf past gate, or churn | `PYMIZU_TAG_BUFFER`/`PYMIZU_TAG_TENSOR` carry bytes; stream can spill. |
| solo | Exactly one past-gate buffer/`Frame`, no other fresh `Frame`, stream fits slot | `PYMIZU_TAG_BUFREF`/`PYMIZU_TAG_FRAMEREF` names own re-sendable region; other leaves inline. |
| shared | Any other case past gate | One list-layout region from `frame_region_write`. |

One checkout/stage → one region/payload. Shared directory: raw stream if it does not
fit beside region name in slot, then tensor sources, fresh `Frame`s, past-gate
buffers in leaf order.

Tensor → tensor leaf. `Frame` → complete nested list-layout node from
`pymizu_frame_node_open`/`mizu_arrow_write`, entry without attributes. Buffer must be
exact `ndarray` → numpy-home tensor leaf, writable on arrival; BUFREF → read-only.

Slot: magic, `PYMIZU_TAG_REGION`, u8 length, region name, stream. No bytes after name
→ entry 0 holds stream. Region leaf = bare `PYMIZU_TAG_ENTRY`, consuming next entry.
Prefix requires magic; stream cannot open a second region or name its own.

### Whole-task pickle and reader lifetime

`Frame` has no inline form; complex-column `Frame` has no list layout. Whole task
pickles for small `Frame` with nothing past gate; other-type past-gate buffer
requiring shared form; peer without `MIZU_CAP_MIZT`; or declined checkout.

Task numpy scalar/0-d array → inline codec numpy row. Temporal scalar → task pickle:
buffer contains bytes, not value.

`codec_reader` opens region once and wraps every entry under one loan; unread entries
→ reject. Region lives until last view of any entry is gone; retaining one small
tensor retains whole region.

## Containers of tensors

Codec-declined list/tuple/dict containing exact `torch.Tensor` → `stage_container`,
using task-frame plans/forms/leaf tags. Stream = container without task tag, read by
codec container reader. Codec accepts no tensor; accepted containers skip
`container_has_tensor`. Peer requires `MIZU_CAP_MIZT`.

Grammar preserves container type; where tasks convert, it is narrower:

- Maximum `PYMIZU_FRAME_LEVELS` levels, `PYMIZU_CODEC_CAP` elements/level.
- Dict keys: any codec scalar. Leaves: codec scalars, tensors, `Frame`s, exact
  C-contiguous `ndarray`s; other buffers → whole-container pickle.
- Arrays arrive writable. Sole large array → shared, never BUFREF; 0-d array →
  tensor leaf retaining rank.
- Repeated container → pickle under codec alias rule `codec_seen`.
- By-value occurrences arrive independently, including repeated tensor or views of
  one torch storage; pickle retains sharing. `PYMIZU_TAG_TENSORREF` requires exact
  bytes/geometry of one live region; occurrences name and share it with each other
  and sender. Slice/reshape of received tensor → value.

Any value outside grammar → whole-container pickle.

## Labeled strings

`StringVector`: numpy-free Python-origin/inline carrier; list subclass with `names`,
`dim`, `dimnames`, `axis_names`; flat column-major values. Slices, copies, pickle,
and rebuilds drop labels. Only `StringVector` receives list-subclass exemption;
ordinary list subclasses retain behavior.

Send validation admits exactly `{names}`, `{dim}`, or `{dim,dimnames}`; checks names
lengths, non-negative int32 dim extents/product, per-axis dimnames lengths, axis-names
length. Values exact `str`/None. Empty/all-None `StringVector` is explicitly character
vector, unlike ordinary list.

Inline, attributed MIZS root, and generic MIZL string-leaf writers share one complete
'I' attribute-blob emitter.

- Labeled emission requires `MIZU_CAP_LABELED_STR`; otherwise send declines, never
  strips labels or uses unlabeled layout. Attributed MIZS also requires
  `MIZS | ATTRS`; labeled MIZL leaf adds these bits to tree conjunction.
- Capable peer lacking MIZS/ATTRS, below-floor value, or churn → labeled inline.
  MIZS sizing/publication includes attribute blob.
- MIZL leaf `data_size` = body+blob; `attrs_size` = blob.
- Attributed string frame columns remain declined; only generic tree elements get
  labeled string view home.

## Factors

`Factor`: immutable standalone carrier on both tiers, with `levels`, `ordered`,
`names`, zero-based public `codes` (`-1` = NA). Owned: zero-based int32 bytes.
Region-backed: private bare `_ShmView` over region's 1-based codes; `_factor_codes`
shifts lazily.

Readers `factor_inline`/`factor_region` (`src/interop.c`) admit exactly
`{levels, class}` or `{names, levels, class}`, range-check codes, reject NA/duplicate
levels and names count != element count. Frame columns retain two-key shape.

`ixw_factor` writes `attr(intv, {[names,] levels, class})`: vector tag at every
length, scalar string for one level, names always strv. Layout roots/leaves share
`mizu_py_factor_body` (1-based codes, NA in band) and `mizu_py_ix_factor_blob` (dict
as complete 'I' stream). Root claims known-NA-free only if body write saw no NA.

Ordered requires `MIZU_CAP_ORDERED`; named requires `MIZU_CAP_LABELED_FACTOR`;
layout also requires `MIZU_CAP_ATTRS` (`mizu_py_factor_caps`). Peer lacking only
ATTRS → inline. Missing shape bit → writer and REF decline at send; never strip
attribute. `mizu_py_factor_arrow` copies codes/levels into blocks freed by its own
pure-C releases.

## Buffer gates, conversion, and stream dispatch

Buffer gate: `PyBUF_ND | PyBUF_FORMAT`; C-contiguous means `strides == NULL`, never
`PyBUF_C_CONTIGUOUS` (implies WRITABLE, rejects read-only view echo). Width-exact
`wire_type_of`: uint8/float64/int32/int64/complex128 → RAW/REAL/INT/INT64/CPLX.
Int64: native `MIZU_TYPE_INT64` 32, `INT64_MIN` missing sentinel, no element
scan/conversion.

Foreign-only conversion (`cvt_for_buffer`, core `mizu_cvt_for_arrow`) for channels
and mixed-language pool/map, non-identity dtypes only: uint64 → INT64 exactly through
`INT64_MAX`, then warns to `MIZU_NA_INT64`; narrow ints widen; bool byte-expands.

Read dispatches on first byte across registered magics; R streams raise informative
"R payload" error. `_read_stream` exposes stream parser for tests.
