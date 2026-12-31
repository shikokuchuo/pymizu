# R interop and mixed-language pools

Python binding sources: `python/pymizu/_r.py` and `src/interop.c`; cross-language maps: `map.md`; core contracts: `../libmizu/DESIGN.md`.

## R peers and workers

- `pymizu.r_launcher()` mirrors mizu's `mizu_launcher()`: its `Channel.create` launcher writes a per-spawn command file and invokes static `mizu-child.R` with `mizu:::peer_main("<token>")` and hex-encoded probed `.libPaths()` in argv, never `Rscript -e`.
- At factory call, `_resolve` probes Rscript and installed mizu with the source-drop path, caches per Rscript, and raises `MizuError` before creating a channel region.
- A pool slot instead spawns `mizu:::worker_main(<token>, <slot>)`.

## Mixed-language pools (Tier A)

- `pymizu.call()` builds a spec from qualified `"mod.fn"` or `source=`, plus args/kwargs. `Pool.submit(spec)` stages it as `'I'` task stream (tag `0x12`) through submit-private `_CallFrame`; `stage_impl` requires exact-type match like `_TaskFrame`. The override ident is the frame's second item.
- The exec hook dispatches on tag before private read. `pool_entry_bytes` resolves INLINE/RAWVEC/STR1/SHM_RAW first with the byte-3 misroute guard; R-magic private frames receive the neutral err stream.
- `pymizu_ix_task_run` decodes from the cursor. It checks `sys.modules` via `PyImport_GetModule`, invoking import machinery only for a first-ever import, then vectorcalls. Alternatively, ast split (`pymizu._exec_source`) binds args in a fresh namespace, naming positional args `_1`, `_2`, etc.
- Submitter identity selects publish format: foreign submitters use err stream (`publish_exc` foreign branch) or foreign result policy; same-language submitters use private envelope. Set handle `peer_lang` and `peer_caps` around publish and recover a decline as the task's err stream.
- `Pool._h._worker_ident()` (cached, re-read while zero) gates private verbs: callable submit, batch, or native-fn map on a foreign pool errors locally and names the spec.
