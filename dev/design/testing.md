# Test fixtures and helpers

Core protocol facts are normative in `../libmizu/DESIGN.md`; update this note with behavior changes.
Test-run rules: `AGENTS.md`.

## Interchange fixtures

`tests/ix_notation.py` loads the vendored corpus and hand-authored `attribute-shapes.txt` verdicts.
`tests/test_interop.py` consumes every attribute ID exactly once via `_read_stream`: accepted rows match the independently parsed notation home; rejected rows raise `MizuError`.
Mizu/pymizu verdict asymmetries remain fixture-driven.

## In-process workers

If spawned workers cannot produce an outcome on cue, join `_pool_worker_join(token, slot)` to `_pool_new`; run `run()`/`leave()` in a daemon thread so controller `stop()` returns cleanly.
Test-only `_exec_fail(1|2)` forces decode failure or vanished-payload LOST publish (`tests/test_pool.py` `test_task_lost`).

## pytest configuration and coverage

`pyproject.toml` sets `minversion = "9.0"`, `testpaths = ["tests"]`, `addopts = ["-ra", "--durations=10"]`, plus individual `strict_config`, `strict_markers`, `strict_xfail`, `strict_parametrization_ids`.
Never substitute `strict`: unpinned CI pytest may expand that umbrella. No custom markers exist; coverage excludes `if TYPE_CHECKING:` blocks.

Run `coverage run -m pytest tests/`, then `coverage combine`, `coverage report`, `coverage erase`.
`conftest.py` arms child/worker interpreters via `COVERAGE_PROCESS_START`.

## Cross-language tests

- `tests/test_crosslang.py`/`tests/r_host_roundtrip.R` use `MIZU_DROP_SOURCE` both directions; they skip without `Rscript` and installed R `mizu` with source-drop support.
- `r_mizu` uses shipped `pymizu.r_launcher()`, catching `MizuError` as skip; probe logic belongs only in `_r.py`. `test_r_launcher_missing_rscript` runs without R.
- `tests/test_crosslang_pool.py`/`tests/test_crosslang_map.py` use `pymizu.r_launcher()` fixtures with R workers as mixed-pool/cross-language-map acceptance gates.
- Torch cases skip without torch; `test_r_torch_peer` also requires R's torch. Only CI's `torch` leg has torch beside R.
- `test_r_peer_relays_a_tensor_by_reference` sends a DLPack producer over numpy, so it runs on every R leg.

## Other suites

- `tests/test_no_numpy.py` uses a subprocess `PYTHONPATH` shim making `import numpy` raise `ImportError` in driver/workers; `_TAG_MV` memoryview rows replace `_TAG_NP`.
- `tests/test_prune.py` hard-kills a creator for `prune()`; `tests/test_trace.py` covers trace hooks; `tests/test_arrow.py` covers Arrow exchange.

## Tensor tests

`tests/test_tensor.py` runs numpy-homed cases everywhere; `needs_torch` skips without torch, installed only on CI's `torch` leg.
Coverage: both carriers per dtype, compaction bound, by-reference relay under each home with immediate post-send sender drop, numpy home, `_TensorView` exports, capability gate, task-frame leaves/shared region, hostile by-name leaves, and torch/numpy-blocked subprocess homes.

Every build provides test-only seams:

- `_tensor_view`: bare view over layout bytes.
- `_tensor_ref`: resend identifier or `None`.
- `_tensor_classify`: verdict under accepted-kind mask.
- `_tensor_live` and `_pickle_dump_count`; the latter counts every transport dump to assert a payload never reached pickle.

`tests/helpers.py` `mizt_layout` encodes layout independently of the writer.
`tests/test_fault_hooks.py`'s `view-protect` fails one writable-tail upgrade.

## Bundle tests

`tests/test_bundle.py` covers self-contained protocol-5 fallback: inline/spilled sends, worker results, rejected task frames, single-dump reducers, writable buffers, malformed envelope/buffer consumption.
`tests/test_no_numpy.py` proves built-in-only receipt without numpy; `tests/test_no_cloudpickle.py` covers this fallback through stock pickle.

## Asyncio tests

`tests/test_aio.py` covers `asyncio.run` units, edge accounting via `notify_sends` on `Channel.info()`/`Pool.dump()["local"]`, quantum splitting, cancellation detachment, and one-consumer refusals.
An in-process channel pair publishes synchronously from the loop thread; a worker publishes behind a busy-waited loop so the burst deterministically beats the drain.
Pool legs use `_pool_new`/`_pool_worker_join`, with worker `run()` in a daemon thread.

`tests/test_fault_hooks.py`'s `recv-avail` pauses nonblocking batch receives after availability probe, allowing arrival before the core read.

## Channel teardown

`close_signal()` is the peer's verb; host calls short-circuit their own receive.
The shared closed word checks either bit, so host receive reports CLOSED after its rx ring drains.
Echo teardown uses a peer that breaks on a stop value or reads echoes before signalling; in the first form, child-epilogue close lands CLOSED.
