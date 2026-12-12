# pymizu

Python binding for libmizu: lock-free shared-memory IPC (SPSC channels and
work-stealing task pools) via the raw CPython C API. Pre-1.0 (beta; the
API can still change). The version is tag-derived (see Build and test).
License: MIT.

Sibling repos, normally checked out alongside this one: `../libmizu` (the C
core, the upstream design authority: `../libmizu/DESIGN.md`) and `../mizu`
(the R package). Their `AGENTS.md` files do not load from here: read the
sibling's `AGENTS.md` before working in it.

## How these notes are organised

This file holds what applies to every task: requirements, layout, commands,
rules and conventions. Subsystem mechanics are in `dev/design/`: read the
matching file before changing the code it covers, and update it in the same
change.

| Before changing | Read |
|---|---|
| `stage_impl`, the staging tiers, `src/layout.c`, the private codecs | `dev/design/staging.md` |
| `_ShmView`, the view cache, REF reads | `dev/design/zero-copy.md` |
| `src/interop.c`, `src/interop_frame.c`, `src/shmframe.c`, `Frame`, Arrow exchange | `dev/design/arrow.md` |
| `python/pymizu/_r.py`, `pymizu.call()` specs, R peers and workers | `dev/design/interop.md` |
| The pool surface, GIL policy, join tokens, the stop gate, private constants | `dev/design/pool.md` |
| `python/pymizu/_aio.py`, `python/pymizu/_executor.py`, `MizuNotify` | `dev/design/async.md` |
| `src/map.c`, `python/pymizu/_map.py` | `dev/design/map.md` |
| Test fixtures, in-process workers, cross-language and asyncio tests | `dev/design/testing.md` |
| `setup.py` build profiles, the docs build, the CI and publish workflows | `dev/design/tooling.md` |

When adding to these notes: a rule that applies to every task goes here, a
description of how a subsystem works goes in `dev/design/`, and history
(commit ids, dates, phase numbers, what changed) goes in neither.
`python3 tools/check_agents_md.py` (`make check-notes`) checks that every path
and identifier the notes name still exists and that this file stays within
its size budget; run it after editing them.

## Requirements

- Python >= 3.11, 64-bit platform. Linux: kernel >= 5.3. macOS: 10.15
  (the parker's `UL_COMPARE_AND_WAIT_SHARED` ulock opcode). Windows: the
  build requires clang-cl (see Build).
- Raw CPython C API only — no pybind11/Cython/cffi. No numpy at build
  time (buffer protocol only; numpy is imported at runtime when present,
  the `pymizu[numpy]` extra). cloudpickle is the `pymizu[cloudpickle]`
  extra.
- Free-threaded CPython (3.13t) is out of scope for v1 — the GIL policy
  assumes a GIL. (A local `.venv-ft/` 3.14 freethreaded venv exists for
  exploratory checks only.)

## Layout

- `src/_pymizu.c` — the extension module (`pymizu._pymizu`): `_Channel` /
  `_Pool` / `_Task` handles, stage/read/check callbacks, verb wrappers,
  sentinel singletons, the exception hierarchy (`TaskError` with
  remote_type/detail, `WorkerDiedError` with slot/pid,
  `TaskLostError` for the no-death-verdict lost task), the
  `_Caught` outcome box the collect veneer unwraps and raises, and the
  `MizuNotify` notify records bridging the core's notify endpoints to
  asyncio (see Conventions). The
  create/attach/join verbs share `token_valid`, `parse_ident` (the
  test-only `_ident` override), and `handle_ctx_alloc`.
- `src/map.c` / `src/pymap.h` — the `Pool.map` region layer (see
  Conventions); `pymap.h` is its interface to `_pymizu.c` (capsule names,
  the wire-type gate, registration).
- `src/interop.c` / `src/interop_frame.c` / `src/shmframe.c` — the 'I'
  interchange codec: the value walk and builder over the core's cursor,
  the pymizu.Frame object (the type, methods, the Arrow export, the
  pickle form — `pyframe.h` carries the structs shared with the wire
  side), and the export-provenance registry (`shmframe.c`). The Arrow →
  MIZL frame writer is the vendored core's (`arrow.c`; see
  Conventions). `pyinterop.h` is their interface to `_pymizu.c`;
  `pyshmframe.h` carries the pulled-batch stream state shared by the
  frame paths.
- `src/vendor/libmizu/` — vendored libmizu core (generated; see Vendoring).
- `python/pymizu/` — the Python package. `child.py` / `worker.py` are the
  spawned-process entries (`python -m pymizu.child <token>`,
  `python -m pymizu.worker <suffix> <slot>`). `_r.py` holds the R-peer
  launcher (`pymizu.r_launcher()`; see Conventions). `_aio.py` is the
  asyncio drain half (see Conventions), `_map.py` the map orchestration,
  `_executor.py` the `concurrent.futures` adapter. Ships `py.typed` and
  the `_pymizu.pyi` stub as package data.
- `tests/` — pytest; see Testing.
- `benchmarks/` — `mizu-bench.py` (the report, asserting nothing, and the
  row registry and runner of the managed benchmark driver; `notes.md` holds
  the driver's per-release tables), `crosslang-map-bench.py` (the
  cross-language map comparison), `crosslang-channel-bench.py` (the
  cross-language channel comparison), and `mizu-stdlib-bench.py` (stdlib
  comparison).
  Task callables live in `benchmarks/tasks.py` (same by-reference pickle
  reason as `tests/helpers.py`).
- `docs/` — the documentation site, built with
  [Great Docs](https://posit-dev.github.io/great-docs/):
  `docs/index.qmd` is the landing page, `docs/user_guide/` the
  hand-written guides (numeric prefixes order the sidebar, `guide-section`
  frontmatter groups it), `docs/great-docs.yml` the config (site/canonical
  URLs, GitHub link, the `reference:` section list, `parser: numpy`, and the `authors:` block;
  `CITATION.cff` sits at the repo root). The README is the short pitch;
  the long-form details live here (as mizu keeps them in its vignettes). Builds live in `docs/_quarto/` and output in
  `docs/_site/` (both gitignored); `docs/_freeze/` is committed, so CI
  does not re-execute the guide's process-spawning examples.

## Build and test

```sh
pip install .            # builds the extension (setuptools backend)
pip install -e ".[dev]"  # editable + dev tools (pytest, ruff, pyrefly, ...)
python -m pytest         # testpaths/addopts configured in pyproject.toml
python -O -m pytest tests/test_aio.py::test_channel_spin_arm_errors -q # optimized rollback regression
make test-hooks          # dedicated MIZU_TEST_HOOKS objects + injector tests
make test-debug-hooks    # combined MIZU_DEBUG + hooks build + full suite
make check-release-hooks # forced release rebuild + hook/debug absence proof
make verify-vendor       # verify every vendored source and fixture digest
bash tools/test-sanitize.sh # Linux debug+hooks clang ASan/UBSan, all C
ruff check python tests benchmarks          # lint (config in pyproject.toml)
ruff format --check python tests benchmarks # format gate (CI enforces)
pyrefly check            # typecheck (min-severity = "warn": warnings fail)

make help    # the self-documenting developer interface: install, test,
             # lint, check-format, type-check, check (pre-push gate),
             # build, docs, docs-preview, clean

# The only regression check: a paired comparison of the working tree with a
# ref, from two fresh builds (dev/design/tooling.md). Quote its table in the
# pull request; never rerun it until it passes.
python3 ../libmizu/tools/bench.py ab --base <ref> [--row <id> ...]

great-docs build       # build the docs site (config docs/great-docs.yml)
great-docs preview     # local preview server
great-docs check-links # validate links in the built site
```

The `.venv` install is non-editable: after editing `python/`, reinstall
(`pip install .`) or tests import the stale copy. After editing `src/`
(C), use `pip install . --no-cache-dir`: the version string is unchanged
by source edits, so pip's wheel cache silently serves the previous build
(the install "succeeds" with the old `.so` — the tell is a test that
fails against code you just wrote; `--no-cache-dir` is cheap insurance).
`make install` and `python setup.py build_ext --inplace` do not have the
problem.

`.pre-commit-config.yaml` runs the standard hygiene hooks plus
`ruff-check --fix` and `ruff-format`. The ruff version is pinned
identically in the pre-commit rev and `dev` extra (currently 0.14.0);
CI installs the `dev` extra, and `test_package.py` checks the two pins. A
formatter version skew fails the `ruff format --check` gate, and the
tree is format-clean under the pinned version (keep it that way: run
`ruff format` before committing).

## Vendoring

`tools/vendor-libmizu.sh` (pin in the script) flattens libmizu's `mizu.h`,
`mizu_ext.h`, `internal.h`, `mizu_attr.h`, and all core TUs except `bytes.c`
(upstream's C reference binding, which this binding replaces) and `ext.c` (the exported
FFI half of `mizu_ext.h` — TUs inline their own copies from the header) —
nothing references either's symbols — into `src/vendor/libmizu/`,
with a VENDOR shasum record and a self-grep gate for stray sora/mori
remnants. The manifest covers every copied source, header, and interop
fixture: `cases.txt`, `corpus.txt`, `layout.txt`, `policy-parity.txt`, and
`attribute-shapes.txt`. `tools/verify_vendor.py` verifies it without
regenerating, resolves
paths from its recorded repository base regardless of CWD, and rejects
modified, missing, and unrecorded generated files. A dirty local re-vendor
requires explicit opt-in and records a content-sensitive `-dirty-<digest>`
commit pin. The pin tracks the R package's pin. The package's own TUs
(`_pymizu.c`, `map.c`) compile against `mizu_ext.h` (the binding-author
tier: version-pinned per libmizu minor release, may change without
deprecation), never `internal.h` — only vendored core TUs include it.
Vendored files are never edited by hand: changes go upstream to libmizu
and are pulled by re-running the script (`LIBMIZU_SRC=~/r/libmizu
tools/vendor-libmizu.sh` for a local checkout at the requested ref; a
dirty checkout additionally needs `LIBMIZU_ALLOW_DIRTY=1`).

## Rules and conventions

- For every new wire-format, ordering, lifetime, or memory-safety invariant,
  add a test, assertion, or other executable check.
- Use `PYMIZU_ASSERT` (`src/pymizu_assert.h`) instead of ordinary C `assert`
  in binding sources. Rebuild release before any benchmark report; never
  hand-edit a benchmark record file or the generated tables in
  `benchmarks/notes.md`.
- Sentinels map to Python singletons; `MIZU_ERR` maps to an exception
  hierarchy mirroring the R package's classed errors. The mapping is
  per-verb, not global.
- Pickle protocol pinned to 4 (homogeneous pools can mix Python point
  versions). Task callables must be importable references under stock
  pickle; cloudpickle lifts that when installed. The channel peer
  program is always a UTF-8 source string (MIZU_DROP_SOURCE drop).
- Docstrings follow the Great Docs NumPy style (`parser: numpy`):
  `Parameters` / `Returns` / `Raises` sections with bare parameter names
  (no types — the signature's hints are authoritative), Great Docs
  interlinks (`` [`Pool.map()`](`pymizu.Pool.map`) ``) instead of RST
  roles, and executable ```{python} `Examples` cells on the primary entry
  points (they run at docs build; keep them under ~2 s, displayed values
  as top-level expressions). Prose paragraphs belong before the first
  section header — text after a section header parses as a section entry
  and griffe reports "Could not parse line". Docs cells (guides and
  docstring examples) run in a Jupyter kernel that already has a running
  event loop: never `asyncio.run()` there — use top-level `await`.
- Comments: keep only succinct, non-obvious rationale or contracts that code
  cannot express; drop restatement, duplicates, history and plan ids, and test
  narration. For any invariant code can enforce, make the code authoritative
  with a static assertion, assertion, type, or test; do not restate the
  condition in a comment.
- `CHANGELOG.md` (Keep a Changelog) entries are user-facing: the observable
  symptom or behavior and its trigger, never the internal mechanism (name
  the verb that hung, not the lock that raced). Before committing, re-read
  every new entry without the diff: if it explains how the fix works or
  requires implementation knowledge, rewrite it around the affected public
  operation, its trigger and the observable result. Public API names are
  allowed; implementation-only vocabulary is not. Entries carry no
  performance numbers (write "Faster X on Y"; the evidence is the `ab` table
  in the pull request).
- Docs prose: plain wording in running prose (README, guides, public
  docstrings), but keep the "term — gloss" em-dashes in bullets, definition
  lists and tables.
- Commit messages: a short single-line summary, no body — describe the
  change, don't enumerate every file or edit.
- PR descriptions: brief, tidyverse-style plain English.

## Testing

- Always run pytest with the repository root as the process working directory.
  Absolute test paths, `-c /path/to/pyproject.toml` and `--rootdir` do not set
  the working directory. From another checkout, change into the repository
  first or use `make -C /path/to/pymizu test`; do not invoke pytest from a
  sibling checkout against `/path/to/pymizu/tests`. Otherwise spawned workers
  fail remotely with `ModuleNotFoundError: No module named 'tests.helpers'`.
- Task callables used in pool tests live in `tests/helpers.py`, not the
  test modules: pickle sends them by reference, so spawned workers must
  import them. The root `conftest.py` puts the repo root on the test process's
  `sys.path`; workers inherit the repository-root working directory and get it
  as `sys.path[0]`.
- Fixtures, in-process workers, cross-language and asyncio test notes:
  `dev/design/testing.md`.
