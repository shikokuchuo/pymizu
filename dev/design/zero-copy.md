# Zero-copy views

Sources: `src/_pymizu.c` (`_ShmView`, `_ShmOwner`, `MizuViewCache`), `src/tensor.c` (`_TensorView`).
This file covers the Python binding.
Core protocol facts (wire format, parker, notify endpoints, payload tiers, the 'I'
interchange codec, retain table, zero-copy, pool mechanics, morsel protocol) are
normative in `../libmizu/DESIGN.md`.
Keep this file current in the same change that alters the behaviour it describes.

## Views

Zero-copy SHM_VEC/REF reads hold the region's `_ShmOwner` (shared
mapping owner) and sub the refcount in `tp_dealloc` (a fork guard skips
a child's sub). An attribute-free MIZH atomic root wraps as a
`_ShmView`, one exporter per view, exporting a read-only 1-D buffer so
the user object (a numpy array via `np.frombuffer`, or a memoryview)
pins the mapping through the buffer protocol. `.refcount` / `.flags`
read the region's zc words (introspection; flags bit 0 is REFHELD).
MIZS roots wrap as string views, MIZL trees as lists or dicts of views,
and REF paths resolve through the tree walk. An attributed MIZS root or
string leaf keeps its blob pointer and wraps in O(1): `names`, `dim`,
`dimnames` and `axis_names` decode and cache on first access. The shared
reader admits exactly `{names}`, `{dim}`, or `{dim,dimnames}` and validates
names lengths, dim product and extents, dimnames lengths and axis-names
length. Unsupported or stale blobs fail informatively, never silently drop.
`to_list()` materializes a label-preserving `StringVector` when attributes
are present. A pristine whole string view can REF re-send; an attributed
one additionally requires the peer's `MIZU_CAP_LABELED_STR` and `ATTRS`
bits, and a tree-borrowed leaf still goes by value. REF validation scans
the complete blob with the core cursor without decoding labels into Python
objects; the materializing reader remains the informative error path.
An attributed MIZH root or MIZL leaf of the factor shape wraps as a
`Factor` over a bare borrowed `_ShmView` it keeps private
(`dev/design/staging.md`). A root `Factor` re-sends by REF when the peer
has `MIZU_CAP_ATTRS` plus the ordered and named-factor bits its blob
needs; a leaf goes by value. Its public codes are an owned copy, so no
user object aliases the factor's region.
Supported R attribute shapes take their documented Python homes; unsupported
shapes remain informative errors, never silent drops. A per-handle view cache
(`MizuViewCache`, LRU,
`MIZU_OPEN_CACHE_MAX` entries, hung off `binding.ctx`, mirrored on the
handle for teardown after destroy) maps region name to owner: a hit
does the counted add (`mizu_zc_ref`) without a fresh open/mmap. Before
any lookup, the reader bounds the name, rejects embedded NUL, and applies
the core's exact `mizu_name_valid()` grammar. A malformed name is a corrupt
payload; only a validated name whose open fails marks the region vanished.
Only the mapping is cached — layout validation runs per read. An evicted
owner's mapping closes when its last view is gone.

## Tensor views

A MIZT region, a list-layout tensor leaf (directory tag 34) and a 0x14
stream item all wrap as a `_TensorView` (`src/tensor.c`).

- A region-backed view holds the region's `_ShmOwner` and counts like a
  `_ShmView`: its own count for a MIZT region, the tree's loan anchor for a
  leaf. The wrap sites are `view_wrap_region` (the MIZT magic, the aux
  cross-checked against the validated total), `tree_element` in
  `src/interop.c` (`mizu_mizl_tensor` on the entry) and
  `mizu_py_view_resolve_tensor`, which a task frame's by-name leaf and a REF
  slot with a home use. It sets the view's home from that byte before the wrap
  policy runs, and rejects a home past the last and any target that is not a
  tensor.
- Every region wrap calls `mizu_shm_view_rw` after validation. A fresh MIZT
  open is already writable; a list-layout root, and a cached mapping whose
  region was recycled from a vector layout, have a read-only tail that this
  upgrades. On failure no view is built and the caller keeps or drops the
  count as for any failed wrap. The upgrade covers the whole tail and is
  sticky, so sibling views of that mapping lose the stray-write guard.
- A stream item's data is copied into 64-byte-aligned owned storage, since
  the stream carrier guarantees no alignment.
- The view exports DLPack (`__dlpack__`, a legacy capsule whose deleter takes
  the GIL and drops the view) and a writable PEP 3118 buffer. bfloat16 has no
  buffer format and raises `BufferError`. `copy=True`, `read_only=True`, a
  stream and a non-CPU device raise `BufferError`.
- Writes through any home reach the region and every other holder. There is
  no synchronization: concurrent access needs a single writer.

The wrap policy (`mizu_py_tensor_home_steal`) picks the object the user gets:
`np.asarray(view)` for home byte 2; else `torch.from_dlpack` over a capsule
built in C when torch is already in `sys.modules`, or is imported because
the home byte is 1 (a failed import is remembered); else `np.asarray(view)`
when numpy imports and the dtype has a buffer format; else the view. An
absent or declining backend falls to the next home and never fails the
receive.

The live-view table maps a region-backed view's data pointer to its layout
and mapping. Entries are embedded in their views and chained in a fixed
bucket array, so registering cannot fail and two wraps of one cached mapping
are two entries: the first to die does not end by-reference relay for the
other. A hit is never stale: a registered view holds its mapping, and the
address cannot be reused while it lives. Empty tensors are not registered. `mizu_py_tensor_live` is the number of
registered views; while it is zero the send paths skip the probe.
