# R interop and mixed-language pools

Sources: `python/pymizu/_r.py`, `src/interop.c`. The cross-language map is in `map.md`.
This file covers the Python binding.
Core protocol facts (wire format, parker, notify endpoints, payload tiers, the 'I'
interchange codec, retain table, zero-copy, pool mechanics, morsel protocol) are
normative in `../libmizu/DESIGN.md`.
Keep this file current in the same change that alters the behaviour it describes.

## R peers and workers

R interop: `pymizu.r_launcher()` (`python/pymizu/_r.py`) mirrors the R
package's exported `mizu_launcher()` — a `Channel.create` launcher
spawning the peer through mizu's static `mizu-child.R` runner with the
entry expression (`mizu:::peer_main("<token>")`) and the probed
`.libPaths()` hex-encoded in argv; never `Rscript -e` (it writes a
per-spawn command file). The probe (Rscript + an installed mizu with
the source-drop path) runs at factory call, cached per Rscript, and
fails fast with `MizuError` before any channel region exists
(`_resolve`).
The same `r_launcher()` serves pools: called with a slot it spawns
workers (`mizu:::worker_main(<token>, <slot>)`).

## Mixed-language pools (Tier A)

Tier-A mixed-language pools: `pymizu.call()` builds a task
spec (qualified `"mod.fn"` name or `source=`, args/kwargs) and
`Pool.submit(spec)` stages it as the `'I'` task stream (tag 0x12)
via the submit-private `_CallFrame` (exact-type match in
`stage_impl`, the `_TaskFrame` pattern; the override ident rides the
frame's second item). The exec hook dispatches on the tag ahead of
the private read (`pool_entry_bytes` resolves INLINE/RAWVEC/STR1/
SHM_RAW first; byte-3 misroute guard; an R-magic private frame gets
the neutral err stream), and `pymizu_ix_task_run` (interop.c)
decodes straight off the cursor: sys.modules-first resolution
(`PyImport_GetModule`, the import machinery only on a first-ever
import) + vectorcall,
or the ast split (`pymizu._exec_source`) with args bound in a fresh
namespace (`_1`, `_2`, ... for positional). The task stream's
submitter identity keys the publish formats: foreign → the err
stream (`publish_exc`'s foreign branch) / the foreign result policy
(the handle's `peer_lang`/`peer_caps` set around the publish, a
decline recovered as the task's err stream); same-language → the
private envelope. The pool word (`Pool._h._worker_ident()`, cached
re-read while 0) gates the private verbs: a callable submit, batch
or native-fn map on a foreign pool errors locally naming the spec.
