# Zero-copy views

Sources: `src/_pymizu.c` (`_ShmView`, `_ShmOwner`, `MizuViewCache`).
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
