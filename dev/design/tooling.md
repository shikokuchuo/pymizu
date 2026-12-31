# Build profiles, benchmarks, docs, CI and releases

This note covers pymizu build profiles, specialized checks, benchmarks, docs,
CI and releases. Update it with behaviour changes. `../libmizu/DESIGN.md` is
normative for core protocol and mechanics.

## Build profiles and hooks

- The vendored core carries no comments, to keep the sdist small:
  `tools/vendor-libmizu.sh` runs `tools/strip_c_comments.py`, which replaces
  each comment with its newlines, so line numbers match the pinned commit. Read
  the commented source and the header contracts in `../libmizu`.
- `setup.py` lists `_pymizu.c` and the vendored core in `ext_modules`. Its
  `build_ext` forces clang-cl on Windows because setuptools' msvc backend
  resolves `cl.exe` and ignores `CC`.
- Release, `PYMIZU_DEBUG=1`, `PYMIZU_TEST_HOOKS=1` and sanitizer profiles
  compose with separate object directories. Unix LTO is release-only. A profile
  stamp relinks the shared final extension when its profile changes.
- Controlled Linux profiles define `_GNU_SOURCE`; clang-cl release defines
  `NDEBUG`.
- Use `PYMIZU_ASSERT` from `src/pymizu_assert.h`, not C `assert`, in binding
  sources. Under `MIZU_DEBUG` it aborts with file and line; otherwise its
  expression is not evaluated.
- `test_hooks.c`, injector call sites and registrations compile only into hook
  objects. `Pool.dump()["tasks"][*]["waiter"]` is the stale-announce oracle.

| Check | Required behaviour |
|---|---|
| `make test-hooks` | Puts in-place `python/` on `PYTHONPATH` because `.venv` is non-editable. Covers task-wrapper/result allocation failures, the `r_attrs` observer, real pool reservation rewrite, frame-pickle int32 geometry boundaries and release assertion no-evaluation. |
| `make test-debug-hooks` | Runs the full suite with combined debug + hook objects, including the aborting assertion probe. |
| `make check-release-hooks` | Forces release restoration; rejects injector, stop-hook, view-protection, test-only Arrow and debug assertion symbols; requires production `mizu_arrow_write`. |
| `tools/test-sanitize.sh` | Builds every binding and vendored TU with debug assertions, hooks and clang ASan/UBSan, then runs the full suite with spawned processes inheriting the runtime. CPython leak detection stays off. |

Set `PYMIZU_SAN_TEST_TARGET` for a focused sanitizer canary; CI runs the full
suite. Rebuild release before any benchmark report run.

## Benchmarks

Run the shared driver from the repository root. Scripts print timings and
assert nothing; only `ab` determines regressions.

```sh
python3 ../libmizu/tools/bench.py list
python3 ../libmizu/tools/bench.py ab --base <ref> [--tag <tag> | --row <id> ...] \
    [--tau <fraction>] [--timeout <seconds>] [--output <path>]
python3 ../libmizu/tools/bench.py record --minor <tag> --latest <tag> \
    [--platform <id>] [--release-ab <path>]
python3 ../libmizu/tools/bench.py render
python3 ../libmizu/tools/bench.py lint
```

### Runner and registry

- `benchmarks/mizu-bench.py` is the report and canonical runner; importing it
  starts nothing. `GROUPS` is the row registry; `--list`, `--group <name>
  --json` and `--selftest` serve the driver. Report sections reduce shared
  workload closures to a best of three.
- A row is one fixed-count loop with setup and teardown. A group shares a
  process and runs in registry order; `map` rows share one pool. Ids, units and
  directions mirror mizu's registry where applicable.
- Probation-only groups: `mapskew`, `mapnative`, `mapspecstream`, `stringlist`,
  `stringnamed`, `frame`, `framemap`, `framepickle`, `framesend`, `bundle`,
  `readydrain`, `tensor` and `tensortorch`.
- `tensor` times n-D float32 array arguments against the generic fallback in
  releases without tensor support. `tensortorch` uses `torch.Tensor` arguments;
  arms install no torch, so its rows are `na`.
- `channel.ready_drain` compares symmetric zero-timeout `recv_batch` and
  `_recv_burst` calls draining one ready item with larger requested capacity.
- Separate `framemap` permits `na` without `Frame` mapping while retaining
  `frame.byname.wide` in `ab`; separate `stringnamed` accommodates older bases
  declining the named `StringVector`.
- The report prints `framepickle` serialized sizes without timing comparison.
- Each row takes one discarded warm-up and five `time.perf_counter_ns()`
  samples with a fixed count targeting at least 20 ms on the primary host. The
  runner reports only `min_ms`; increase the count when the driver's 5 ms floor
  is not met.

### Arm adapter and records

- `tools/bench-arm.sh` is the driver's only runner adapter. Its interface is
  `list`, `build <source-dir> <arm-dir>` and `run <arm-dir>
  <runner-arguments>`.
- An arm is a fresh venv of the driver's interpreter, checked against
  `requires-python`. A wheelhouse keyed by `tools/bench-requirements.txt`
  SHA-256 and interpreter tag supplies exact pins; only a new key needs the
  network. Package installation uses `--no-index --no-cache-dir
  --no-build-isolation` and `SETUPTOOLS_SCM_PRETEND_VERSION`: the release
  version for a release tag, local `0.0.0+<identity>` otherwise.
- Every mizu, pymizu and libmizu arm requires LTO. The adapter supplies
  `-flto` for releases predating the `setup.py` pin and rejects extensions
  compiled without it.
- The adapter removes ambient import-path, interpreter, compiler, linker, make,
  pip and search-path variables plus `PYMIZU_DEBUG`, `PYMIZU_TEST_HOOKS` and
  `PYMIZU_SANITIZE`. It rejects build logs with debug, hook or sanitizer
  defines. It forces `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and
  `VECLIB_MAXIMUM_THREADS` to 1 for every runner.
- The selftest reports package and extension paths in the controller and one
  spawned worker through `module_paths` in `benchmarks/tasks.py`; the adapter
  checks the installed version.
- Only the driver writes `benchmarks/records/<id>.json` (one per platform) and
  generated tables in `benchmarks/notes.md`. `MANIFEST.in` prunes `benchmarks`
  from the sdist.

### Comparison and record rules

- `ab` builds the base ref and working tree as fresh arms, pairs invocations by
  group and judges each selected row on an exact 99% interval against `--tau`
  (default 0.05). The guarantee is per row, not family-wise across a core run.
- `ab` exits 0 passed, 1 regressed, 3 inconclusive at 40 pairs, or 2 for build,
  harness or protocol errors. Progress and diagnostics use stderr; `--output`
  names the versioned result JSON.
- Use `ab` for every revision comparison fitting the mean-per-operation
  protocol. Register one-off rows without the `core` tag and select them with
  `--row`. There is no arbitrary-command comparison mode.
- Report-only workloads cannot support regression verdicts or durable
  before/after claims: registry-external map compute, scaling and skew rows;
  conversion and codec staging; task arguments; foreign matrix rows; frame
  rows; frame-map shape comparison; event-driven and executor rows;
  `mizu-stdlib-bench.py`; `crosslang-*` scripts; and every other unregistered
  workload. Their figures may illustrate diagnostics.
- Report deterministic allocation or operation counts directly, never through
  timing comparison. Never quote stored cells as verdicts; values from
  different record runs are orientation only.
- Do not cite raw result paths in `benchmarks/notes.md`. Edit only its
  Calibration section by hand.
- Tag a row `core` only after a clean-tree A/A run (`ab --base HEAD`, 20 pairs,
  default `--tau`) passes on the primary host and the row compares with the
  previous release. Rows for APIs absent there stay non-core through their
  first release and in probation-only groups, but remain recorded and selectable
  against a suitable base.
- Rows in a group may share state. `ab` fails with a harness error if any row
  in a selected row's group is `na` in one arm or only in some invocations.
- Every PR that changes `src/` or `python/` quotes the `ab` stdout table, run
  before the push whatever the change is for, and earlier replicated results;
  release-record PRs quote the release table. Changelog entries carry no
  numbers.
- Use `list` to discover rows. Results and records share `protocol`, `runner`
  and driver provenance. Recorded registry tags are provenance, not verdicts or
  current eligibility.
- Never rerun `ab` automatically until an inconclusive or regressed result
  passes. Independent replication reports earlier results and does not inherit
  the single-run error budget. Fix harness errors before rerunning.
- If `ab` or `record` may outlast a foreground command limit, run it in the
  background, monitor stderr and let it finish. Primary-host core runs take
  about 4.5 minutes, or 8.5 minutes when every group needs a second stage.
- Run `record` at pushed `main`, on an unconfined host with a clean tree. A
  later platform record need not have `--latest` resolve to `HEAD`.
- Records store the driver's HEAD and exact source digest; its libmizu checkout
  may be on a branch or dirty. Sampling or reduction changes bump the protocol
  number, which the source digest does not replace.

### Release benchmark sequence

1. At clean, pushed `main`, run `ab --base <previous release tag> --output
   <path>` over default core rows for an advisory verdict.
2. Tag that exact `HEAD` as the release with no intervening source change.
3. Run `record --minor <tag> --latest <tag> --release-ab <path>`. For `0.x.y`,
   keep `--minor` at current `0.x.0`; for `0.x.0`, use its tag for both.
   `--release-ab` requires a clean `HEAD` candidate, default core rows, the
   same protocol and a new tag resolving to `HEAD`.
4. Review every printed `na` (an API present in the release must not be `na`),
   then run `lint`.
5. Commit record and regenerated notes together; quote the step 1 table in the
   PR description.

### Adding a benchmark platform

A platform is one host. Its record stores that host's CPU string and OS family;
only that host can update it.

1. **Requirements:** use 64-bit macOS or Linux, `git`, a C compiler and
   `python3` meeting `requires-python` with `venv`. Arms and results use
   `~/Library/Caches/mizu-bench` on macOS, `$XDG_CACHE_HOME/mizu-bench` or
   `~/.cache/mizu-bench` on Linux, or `MIZU_BENCH_CACHE`; never the checkout.
2. **Checkout:** clone this repository at `main` with release tags (`git fetch
   --tags`) and libmizu as `../libmizu`. The sibling supplies only the driver
   and may use any branch. Satisfy `record`'s clean, pushed `main` requirements.
3. **Host:** use mains power, no low-power mode or other workload, and no
   `taskpolicy`, `nice` or batch scheduler. On macOS, `record` refuses a
   confined process and `ab` warns. On Linux, check CPU governor and power
   profile.
4. **Registry:** run `python3 ../libmizu/tools/bench.py list`; it must print
   every row, proving the adapter and toolchain work.
5. **A/A:** run `python3 ../libmizu/tools/bench.py ab --base HEAD --output
   <path>` in the background and require no harness error (exit 2). For
   inconclusive or regressed rows, find competing host activity and report the
   table with the record. Do not rerun until it passes or retag; only the
   primary host decides `core`.
6. **Platform id:** use lower-case letters, digits and hyphens naming machine
   and OS family, for example `m4pro-macos`. It names the record file and table
   heading and stays bound to the host; `record` refuses a CPU or OS-family
   mismatch.
7. **First record:** run `python3 ../libmizu/tools/bench.py record --platform
   <id> --minor <tag> --latest <tag>` in the background. Reuse other platforms'
   tags, or current `0.x.0` and latest release for the first platform. Omit the
   release-only `--release-ab`. This creates `benchmarks/records/<id>.json` and
   its `benchmarks/notes.md` table.
8. **Review and commit:** review every `na`, run `python3
   ../libmizu/tools/bench.py lint`, commit record and notes together, and quote
   the A/A table in the PR.

At later releases, run the release `record` step with `--platform <id>`,
required once multiple record files exist. A new toolchain or OS needs no flag;
the next `record` stores it.

## Versioning and extras

- Versioning is tag-derived through `[tool.setuptools_scm]`, with no hard-coded
  version. Repository builds need git metadata; all CI checkouts use
  `fetch-depth: 0`. Sdist builds use `PKG-INFO` and need no metadata.
- `__version__` reads installed metadata through `importlib.metadata`, falling
  back from `PackageNotFoundError` to `"0.0.0"`.
- Extras: `numpy` / `cloudpickle` (runtime); `dev` (test/lint/typecheck and
  torch, with the CPU wheel installed first to avoid CUDA); `docs` (render
  dependencies; great-docs is pinned in `docs/requirements.txt`); `all`
  (self-referencing).

## Docs build

Install the pinned toolchain and render dependencies:

```sh
pip install -r docs/requirements.txt
pip install -e ".[docs]"
```

The build puts `python/` on `PYTHONPATH` and imports source pymizu. Build the
extension with `pip install -e .`, or install setuptools and run
`python setup.py build_ext --inplace`. A stale in-place `.so` raises
`ImportError` against current `__init__.py`.

Rendering executes guides and spawns channel/pool processes, requiring numpy,
cloudpickle and jupyter. The static interop page needs R + mizu. Display cell
values as top-level expressions: capture results inside `with Pool.create(...)`
blocks and echo afterward.

## CI and release workflows

### `ci.yml`

- Lint: ruff check, `ruff format --check` and pyrefly, with
  numpy/cloudpickle/pyarrow/polars installed so optional paths typecheck.
- Standalone vendor-integrity leg: needs no sibling checkout.
- Combined debug + hooks leg: full suite.
- `torch` leg: installs the CPU wheel from PyTorch's index and runs tensor and
  interop tests. Other legs install no torch, so torch cases in
  `tests/test_tensor.py` skip there.
- Sdist leg: verifies the sdist carries the vendored C core and builds
  standalone.
- Build matrix: ubuntu 3.12/3.15, macos 3.14/3.15 and windows 3.13/3.15;
  installs, runs import smoke and measures coverage, uploading to codecov from
  ubuntu only.
- `c-coverage`: builds binding C sources with clang instrumentation and
  uploads an lcov report.
- `c-sanitizers`: runs the full sanitizer suite.
- Windows legs add preinstalled LLVM to `PATH` for clang-cl.
- Linux legs run cross-language R tests only with the `CROSSLANG_PAT` secret;
  mizu is private, otherwise steps skip and tests probe-skip. They install
  mizu's same-named branch when present, falling back to `main`.

### `docs.yml`

On `main` pushes, installs `docs/requirements.txt` and the editable `docs`
extra, runs `great-docs build`, and publishes `docs/_site` through `gh-pages`
to GitHub Pages. Enable Pages and set the custom domain in repository settings.
`site_url` + `seo.canonical.base_url` in `docs/great-docs.yml` supply canonical
URLs.

### `publish.yml`

- A `v*` tag push builds the sdist (twine-checked) and wheels, then uploads to
  PyPI through trusted publishing using the `pypi` environment and `id-token:
  write`, with no stored token. Register the publisher on PyPI for this
  workflow and environment before the first tag.
- `workflow_dispatch` builds the same matrix but skips upload, for pre-tag
  validation.
- `[tool.cibuildwheel]` in `pyproject.toml` selects cp312 through cp315, GIL
  builds only, on manylinux x86_64/aarch64, macOS arm64/x86_64 and Windows
  amd64/arm64. Exclude musllinux, i686, win32, PyPy and free-threaded builds.
- Every wheel runs `tools/smoke_wheel.py` from a temporary directory; import
  and a pool round trip must use only the installed wheel.
- The x86_64 macOS override inherits the base environment and pins
  `MACOSX_DEPLOYMENT_TARGET` to 10.15. Cibuildwheel's 10.13 default for
  cp312-cp313 x86_64 would admit systems where the park loop spins. Arm64's
  floor is 11.0; lower values only draw a bump warning.
- Pass the Windows clang-cl `PATH` entry through cibuildwheel's `environment`.
  It evaluates the value as double-quoted bash, so double the backslashes or
  they are stripped. The arm64 runner image installs LLVM at the same path.
- The manylinux_2_28 glibc 2.28 headers predate `MADV_POPULATE_WRITE` (2.35)
  and `MADV_COLLAPSE` (2.37). `internal.h` supplies fallback kernel ABI codes
  and run-time probes, preserving current-distro reservation and huge-folio
  paths in wheels.
- Pin `publish.yml` actions to commit SHAs with version comments because its
  jobs hold the PyPI OIDC token. `ci.yml` and `docs.yml` use sliding major tags.
  `.github/dependabot.yml` updates both forms in one grouped monthly PR.
- `MANIFEST.in` narrows setuptools_scm's tracked-file sdist to package, tests
  and tools. Agent notes, CI, pre-commit and coverage config, Makefile, docs
  sources, agent skill and benchmarks remain checkout-only.
