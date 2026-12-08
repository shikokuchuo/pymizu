# Zero-copy views

Sources: `src/_pymizu.c` (`_ShmView`, `_ShmOwner`, `MizuViewCache`).
This file covers the Python binding.
Core protocol facts (wire format, parker, notify endpoints, payload tiers, the 'I'
interchange codec, retain table, zero-copy, pool mechanics, morsel protocol) are
normative in `../libmizu/DESIGN.md`.
Keep this file current in the same change that alters the behaviour it describes.

## Views

Zero-copy views (SHM_VEC/REF reads): `_ShmView`, one exporter per
view, holds the region's `_ShmOwner` (shared mapping owner) and subs
the refcount in `tp_dealloc` (a fork guard skips a child's sub). It
exports a read-only 1-D buffer, so the user object (a numpy array via
`np.frombuffer`, or a memoryview) pins the mapping through the buffer
protocol. `.refcount` / `.flags` read the region's zc words
(introspection; flags bit 0 is REFHELD). MIZS/MIZL layouts, REF paths into list trees, and R
attributes (names/dim/class) are informative errors, never silent
drops. A per-handle view cache (`MizuViewCache`, LRU,
`MIZU_OPEN_CACHE_MAX` entries, hung off `binding.ctx`, mirrored on the
handle for teardown after destroy) maps region name to owner: a hit
does the counted add (`mizu_zc_ref`) without a fresh open/mmap. Only
the mapping is cached — MIZH header validation runs per read. An
evicted owner's mapping closes when its last view is gone.
