# pymizu

Python binding for libmizu: lock-free shared-memory IPC with SPSC channels and work-stealing pools, implemented with the raw CPython C API.

Sibling repos: `../libmizu` (core and design authority) and `../mizu` (R binding). Their instructions do not load from here: read a sibling's `AGENTS.md` before working there.

## Read before editing

Read the matching design note before changing its subsystem, and update it in the same change. Keep subsystem mechanics there, not here; keep history out of both.

| Before changing | Read |
|---|---|
| `stage_impl`, staging tiers, `src/layout.c`, tensor staging, private codecs | `dev/design/staging.md` |
| `_ShmView`, `_TensorView`, view cache, REF reads | `dev/design/zero-copy.md` |
| `src/interop.c`, `src/interop_frame.c`, `src/shmframe.c`, `Frame`, Arrow exchange | `dev/design/arrow.md` |
| `python/pymizu/_r.py`, `pymizu.call()` specs, R peers and workers | `dev/design/interop.md` |
| Pool surface, GIL policy, join tokens, stop gate, private constants | `dev/design/pool.md` |
| `python/pymizu/_aio.py`, `python/pymizu/_executor.py`, `MizuNotify` | `dev/design/async.md` |
| `src/map.c`, `python/pymizu/_map.py` | `dev/design/map.md` |
| Fixtures, in-process workers, cross-language and asyncio tests | `dev/design/testing.md` |
| `setup.py` build profiles, docs, CI and publish workflows | `dev/design/tooling.md` |

After editing these notes, run `make check-notes`.

## Requirements

- Python >= 3.12 on 64-bit platforms; Linux kernel >= 5.3; macOS >= 10.15. Windows builds require clang-cl.
- Raw CPython C API only: no pybind11, Cython or cffi. NumPy is runtime-optional and must not be a build dependency.
- Free-threaded CPython is out of scope; the GIL policy assumes a GIL.

## Build and test

```sh
pip install -e ".[dev]"
python -m pytest
make check                 # pre-push gate
make help                  # all developer targets
make verify-vendor
python3 ../libmizu/tools/bench.py ab --base <ref> [--row <id> ...]  # pre-push gate for src/ and python/ changes
```

The `.venv` install is non-editable: reinstall after every source edit. Use `pip install .` after `python/` changes and `pip install . --no-cache-dir` after `src/` changes; otherwise pip can reuse a cached wheel and tests silently run the old extension. `make install` and in-place builds avoid this trap.

Run `ruff format` before committing. If changing formatter pins, keep the pre-commit rev and `dev` extra identical (`test_package.py` enforces this).
See `dev/design/tooling.md` for hook, sanitizer, release, benchmark and docs workflows.

## Rules

- Never edit `src/vendor/libmizu/` directly. Change libmizu upstream and re-run `tools/vendor-libmizu.sh`; its pin tracks mizu's. `LIBMIZU_SRC` selects a local checkout at the requested ref, and a dirty checkout also requires `LIBMIZU_ALLOW_DIRTY=1`.
- Package TUs include `mizu_ext.h`, never `internal.h`; only vendored core TUs include the latter.
- Use `PYMIZU_ASSERT` rather than C `assert` in binding sources. Add an executable check for every new wire-format, ordering, lifetime or memory-safety invariant.
- Rebuild release before benchmark reports. Only the paired `ab` comparison determines regressions. Run it against the merge base before every push that changes `src/` or `python/`, whatever the change is for, and quote its table in the PR. Never judge a change too small to measure: only the user waives the run or a regressed/inconclusive verdict. Never rerun to convert such a verdict into a pass, and never hand-edit records or generated tables.
- Docstrings use Great Docs NumPy style with bare parameter names. Put prose before the first section header so griffe does not parse it as a section entry. Keep executable examples under about 2 seconds.
- Docs cells already run inside an event loop: use top-level `await`, never `asyncio.run()`.
- Keep comments limited to non-obvious rationale or contracts; enforce invariants in code or tests instead.
- CHANGELOG entries are succinct. State the public operation, trigger and observable result, not internal mechanisms or performance numbers.
- Push only when the user explicitly requests it, and only after the `ab` run above when the push changes `src/` or `python/`.

## Testing

- Always run pytest with the repository root as the working directory. Absolute paths, `-c` and `--rootdir` do not establish it; from another checkout use `make -C /path/to/pymizu test`. Otherwise spawned workers fail with `ModuleNotFoundError: No module named 'tests.helpers'`.
- Put pool-test callables in `tests/helpers.py` and benchmark callables in `benchmarks/tasks.py`, not test/benchmark modules: stock pickle sends them by reference and spawned workers must import them.
