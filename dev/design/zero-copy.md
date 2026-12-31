# Zero-copy views

Sources: `src/_pymizu.c` (`_ShmView`, `_ShmOwner`, `MizuViewCache`) and `src/tensor.c` (`_TensorView`). Core contracts: `../libmizu/DESIGN.md`.

## Views

- SHM_VEC/REF views hold the region's shared `_ShmOwner` mapping and decrement its refcount in `tp_dealloc`, except in forked children.
- Attribute-free MIZH atomic roots wrap as `_ShmView` with one exporter and a read-only 1-D buffer per view. `np.frombuffer` arrays and memoryviews pin the mapping through the buffer protocol. `.refcount` and `.flags` expose region zc words; flags bit 0 is REFHELD.
- MIZS roots wrap as string views, MIZL trees as lists/dicts of views, and REF paths resolve through the tree walk.
- Attributed MIZS roots/string leaves keep their blob pointer and wrap in O(1); `names`, `dim`, `dimnames`, and `axis_names` decode/cache lazily. The reader admits exactly `{names}`, `{dim}`, or `{dim,dimnames}`, validating names lengths, dim product/extents, dimnames lengths, and axis-names length.
- `to_list()` materializes a label-preserving `StringVector` when attributes exist.
- Pristine whole string views can REF re-send; attributed views also require peer `MIZU_CAP_LABELED_STR` and `ATTRS`, while tree-borrowed leaves go by value. REF validation scans the complete blob with the core cursor without decoding labels into Python; materialization remains the informative error path.
- Factor-shaped attributed MIZH roots/MIZL leaves wrap as `Factor` over a private bare borrowed `_ShmView` (`staging.md`). Roots REF re-send with peer `MIZU_CAP_ATTRS` plus blob-required ordered/named-factor bits; leaves go by value. Owned public codes prevent user aliases into factor regions.
- Supported R attribute shapes use documented Python homes; unsupported or stale blobs fail informatively and never silently drop attributes.

### View cache

Per-handle `MizuViewCache`, an LRU of `MIZU_OPEN_CACHE_MAX` region-name-to-owner entries, hangs off `binding.ctx` and mirrors on the handle for teardown after destroy. Hits do counted `mizu_zc_ref` adds without open/mmap.

Lookup bounds names, rejects embedded NUL, and applies exact `mizu_name_valid()` grammar. Malformed names are corrupt payloads; only a validated name's failed open marks its region vanished.

Only mappings are cached; layout validation runs per read, and evicted mappings close with their last view.

## Tensor views

MIZT regions, list-layout tensor leaves (directory tag 34), and `0x14` stream items wrap as `_TensorView`.

- Region-backed views hold `_ShmOwner`, with their own count for MIZT or the tree loan anchor for leaves. `view_wrap_region` cross-checks MIZT magic/aux against validated total; other wrap sites are `tree_element` (`mizu_mizl_tensor`) and `mizu_py_view_resolve_tensor`. The resolver serves task-frame by-name leaves and REF slots with homes, sets home before wrap policy, and rejects homes past the last or non-tensor targets.
- Validated region wraps call `mizu_shm_view_rw`: fresh MIZT opens are writable, while list-layout roots and cached mappings recycled from vector layouts need read-only-tail upgrades. Failure builds no view; the caller keeps/drops the count as for failed wraps. The sticky whole-tail upgrade removes sibling views' stray-write guard.
- Stream-item data copies into owned 64-byte-aligned storage because the carrier guarantees no alignment.
- Views export DLPack (`__dlpack__`, legacy capsule whose deleter takes the GIL and drops the view) and writable PEP 3118 buffers. bfloat16 has no buffer format; it, `copy=True`, `read_only=True`, stream items, and non-CPU devices raise `BufferError`.
- Writes through any home reach the region and all holders; there is no synchronization, so concurrent access requires one writer.

Wrap policy `mizu_py_tensor_home_steal` selects, in order:

1. Home byte 2: `np.asarray(view)`.
2. Otherwise `torch.from_dlpack` over a C-built capsule when torch is in `sys.modules`, or home byte 1 imports it; failed imports are remembered.
3. Otherwise `np.asarray(view)` when NumPy imports and the dtype has a buffer format.
4. Otherwise the view itself.

Absent or declining backends fall to the next home and never fail receive.

The live-view table maps region-backed data pointers to layout/mapping. View-embedded entries in fixed buckets make registration infallible. Each wrap has an entry; one death does not end another's by-reference relay. Registered views hold mappings, preventing stale hits and address reuse. Empty tensors are unregistered. `mizu_py_tensor_live` counts entries; at zero, sends skip the probe.
