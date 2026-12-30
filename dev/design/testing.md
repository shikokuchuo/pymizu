# Test fixtures and helpers

The rules every test run needs are in `AGENTS.md`; this file covers the fixtures and the per-area test notes.
This file covers the Python binding.
Core protocol facts (wire format, parker, notify endpoints, payload tiers, the 'I'
interchange codec, retain table, zero-copy, pool mechanics, morsel protocol) are
normative in `../libmizu/DESIGN.md`.
Keep this file current in the same change that alters the behaviour it describes.

## Interchange fixtures

`tests/ix_notation.py` loads the vendored corpus and the hand-authored
`attribute-shapes.txt` verdict table. `tests/test_interop.py` consumes every
attribute table ID exactly once through `_read_stream`: accepted rows match
the independently parsed notation home, rejected rows raise `MizuError`,
and intentional mizu/pymizu verdict asymmetries stay fixture-driven.

## In-process workers

A worker's outcome that no spawned worker can produce on cue runs on an
in-process worker instead: `_pool_worker_join(token, slot)` on a
`_pool_new` pool, `run()` + `leave()` in a daemon thread (the `leave()`
is what lets the controller's `stop()` return cleanly), the test-only
`_exec_fail(1|2)` arm on the worker handle forcing the decode-failure /
vanished-payload (LOST publish) branch (`tests/test_pool.py`
`test_task_lost`).

## pytest configuration and coverage

pytest is configured in `pyproject.toml`: `minversion = "9.0"`,
`testpaths = ["tests"]`, `addopts = ["-ra", "--durations=10"]`, and the
four strictness keys written out (`strict_config`, `strict_markers`,
`strict_xfail`, `strict_parametrization_ids`) rather than the `strict`
umbrella, which auto-enables strictness options future pytest releases
add — CI installs pytest unpinned. No custom markers exist to declare.
Coverage excludes `if TYPE_CHECKING:` blocks.

Coverage: `coverage run -m pytest tests/`, followed by `coverage combine`,
`coverage report`, and `coverage erase`; `conftest.py` arms the spawned
child/worker interpreters via `COVERAGE_PROCESS_START` so they measure
themselves too.

## Cross-language tests

Cross-language cases (`tests/test_crosslang.py` +
`tests/r_host_roundtrip.R`, real user programs as MIZU_DROP_SOURCE
drops both directions) skip unless `Rscript` and an installed R `mizu`
with the source-drop path are present. The `r_mizu` fixture dogfoods
the shipped `pymizu.r_launcher()` — it catches the `MizuError` as the
skip, so the probe logic has exactly one home (`_r.py`);
`test_r_launcher_missing_rscript` runs without R.
`tests/test_crosslang_pool.py` / `tests/test_crosslang_map.py` drive
real R workers (`pymizu.r_launcher()` fixtures) for the mixed-pool and cross-language-map acceptance gates.

The torch tensor cases skip without torch, and `test_r_torch_peer` also
without R's torch; of the CI legs only `torch` has torch beside R.
`test_r_peer_relays_a_tensor_by_reference` sends a DLPack producer over a
numpy array, so it runs on every leg with R.

## Other suites

`tests/test_no_numpy.py` exercises the numpy-less paths in a subprocess
whose PYTHONPATH shim makes `import numpy` raise ImportError (the
`_TAG_MV` memoryview rows standing in for `_TAG_NP`), in both the
driver and its spawned workers. `tests/test_prune.py` hard-kills a
creator to test `prune()`; `tests/test_trace.py` covers the trace hook;
`tests/test_arrow.py` covers the Arrow exchange.

`tests/test_tensor.py` covers tensors. Its numpy-homed cases run on every
leg; the cases marked `needs_torch` skip without torch, which only CI's
`torch` leg installs. It covers both carriers per dtype, the compaction
bound, by-reference relay under each home with the sender dropped right
after the send, the numpy home, the
`_TensorView` exports, the capability gate, the task-frame leaves and their
shared region, hostile by-name leaves, and homes with torch or numpy blocked
in a subprocess. Its seams are test-only module functions present in every
build: `_tensor_view` (a bare view over layout bytes), `_tensor_ref` (the
identifier an object would re-send under, or None), `_tensor_classify` (the
classifier's verdict under a mask of accepted kinds), `_tensor_live`, and
`_pickle_dump_count`, which counts every dump the transport makes so a test
can assert a payload never reached pickle. `mizt_layout` in
`tests/helpers.py` encodes a layout independently of the writer. The
`view-protect` hook in `tests/test_fault_hooks.py` fails one writable-tail
upgrade.

`tests/test_bundle.py` covers the self-contained protocol-5 generic fallback:
inline and spilled channel sends, worker results, rejected task frames,
single-dump reducers, writable buffers and malformed envelope/buffer
consumption. `tests/test_no_numpy.py` also proves built-in-only bundle receipt
without importing numpy, and `tests/test_no_cloudpickle.py` covers the same
generic fallback through stock pickle.

`tests/test_aio.py` covers the asyncio surface: `asyncio.run` unit
legs, the edge-trigger accounting (`notify_sends` on `Channel.info()`
and `Pool.dump()["local"]` — an in-process channel pair publishes from
the loop thread synchronously, an in-process worker publishes behind
a busy-waited loop, so the burst deterministically beats the drain),
quantum splitting, cancellation detachment, and the one-consumer
refusals. Its in-process pool legs use `_pool_new` +
`_pool_worker_join` (the worker's `run()` in a daemon thread).

The `recv-avail` hook in `tests/test_fault_hooks.py` pauses nonblocking batch
receives after their availability probe so a test can publish an arrival before
the core read.

## Channel teardown

Channel tests: `close_signal()` is the PEER's verb — the host calling
it short-circuits its OWN recv (the shared closed word checks either
bit, so the host's recv reports CLOSED once its rx ring drains). The
canonical echo teardown is a peer that breaks on a stop value (the
child epilogue's close then lands CLOSED) or reads the echoes before
signalling.
