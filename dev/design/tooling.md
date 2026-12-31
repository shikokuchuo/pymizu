# Build profiles, docs build and CI

How the extension builds, how the docs site renders, and what the workflows do.
This file covers the Python binding.
Core protocol facts (wire format, parker, notify endpoints, payload tiers, the 'I'
interchange codec, retain table, zero-copy, pool mechanics, morsel protocol) are
normative in `../libmizu/DESIGN.md`.
Keep this file current in the same change that alters the behaviour it describes.

## Build profiles and hooks

`setup.py` holds the explicit `ext_modules` source list (`_pymizu.c` + the
vendored core) and a `build_ext` override forcing clang-cl on Windows
(setuptools' msvc backend resolves cl.exe itself and ignores CC). Release,
`PYMIZU_DEBUG=1`, `PYMIZU_TEST_HOOKS=1`, and sanitizer profiles compose and
use separate object directories; Unix LTO stays release-only, and a profile
stamp forces relinking when the shared final extension changes profile.
Controlled Linux profiles all define
`_GNU_SOURCE`; clang-cl release defines `NDEBUG`. `PYMIZU_ASSERT` lives in
`src/pymizu_assert.h`: under `MIZU_DEBUG` it aborts with file and line, and
otherwise its expression is not evaluated. Use it instead of ordinary C
`assert` in binding sources. `test_hooks.c` and every injector call site /
registration compile only into hook objects. `make test-hooks` puts the
in-place `python/` package on `PYTHONPATH` (the `.venv` install is
non-editable) and covers the task wrapper / result allocation failures, the
`r_attrs` observer, the real pool reservation rewrite, frame-pickle int32
geometry boundaries, and release assertion no-evaluation. `make test-debug-hooks` runs the full suite against combined
debug + hook objects, including the aborting assertion probe.
`Pool.dump()["tasks"][*]["waiter"]` is the stale-announce oracle.
`make check-release-hooks` forces release restoration and rejects every
injector, stop-hook, view-protection hook, test-only Arrow, and debug
assertion symbol while requiring production `mizu_arrow_write`. `tools/test-sanitize.sh` builds every
binding and vendored TU with debug assertions, hooks, and clang ASan/UBSan,
then runs the full suite with spawned processes inheriting the runtime;
CPython leak detection stays off. Set `PYMIZU_SAN_TEST_TARGET` for a focused
canary (CI runs the full suite). Rebuild release before any report run.

## Benchmarks

The benchmark scripts are report-only: they print timings and assert nothing. A
regression verdict comes only from the managed driver,
`../libmizu/tools/bench.py`, which is shared by mizu, pymizu and libmizu and
run from this repository's root:

```sh
python3 ../libmizu/tools/bench.py list
python3 ../libmizu/tools/bench.py ab --base <ref> [--tag <tag> | --row <id> ...] \
    [--tau <fraction>] [--timeout <seconds>] [--output <path>]
python3 ../libmizu/tools/bench.py record --minor <tag> --latest <tag> \
    [--platform <id>] [--release-ab <path>]
python3 ../libmizu/tools/bench.py render
python3 ../libmizu/tools/bench.py lint
```

### Parts

- `benchmarks/mizu-bench.py` — the report and the canonical runner. Importing
  it starts nothing: `GROUPS` is the row registry, and the report's first
  sections reduce the same workload closures to a best of three. `--list`,
  `--group <name> --json` and `--selftest` serve the driver. A row is one loop
  of a fixed operation count with its own setup and teardown; a group is the
  rows that share a process, run in registry order (the `map` rows share one
  pool). Ids, units and directions mirror mizu's registry where the scenario
  does. The `mapskew`, `mapnative`, `mapspecstream`, `stringlist`, `stringnamed`, `frame`,
  `framemap`, `framepickle`, `framesend`, `bundle`, `readydrain`, `tensor` and
  `tensortorch` groups are probation-only. `tensor` times n-D float32 arrays
  as task arguments, which a release without tensor support sends through
  the generic fallback, so the rows compare against it. `tensortorch` is the
  same with `torch.Tensor` arguments and is a separate group because a
  benchmark arm installs no torch: its rows are `na` there. `channel.ready_drain` is the nonblocking batch allocation
  row: symmetric zero-timeout `recv_batch` and `_recv_burst` calls each drain
  one ready item with a larger requested capacity. `frame` and `framemap` are
  separate groups because the `framemap` rows are `na`
  against a release that cannot map a `Frame`, which would otherwise take
  `frame.byname.wide` out of an `ab` against that release. `stringnamed` is
  separate from `stringlist` for the same reason: an older base declines the
  named `StringVector`. The report also prints the serialized size of each
  `framepickle` frame, a count that needs no timing comparison.
- Each row takes one discarded warm-up sample and five measured ones on
  `time.perf_counter_ns()`. The count is never sized at run time: a faster arm
  given a longer batch would be measured on a different workload. Choose a
  count for a sample of at least 20 ms on the primary host. The runner only
  reports `min_ms`; the driver applies the 5 ms floor, and the fix for a row
  under it is a larger count in the row's definition.
- `tools/bench-arm.sh` — the arm adapter (`list`, `build <source-dir>
  <arm-dir>`, `run <arm-dir> <runner-arguments>`); the driver calls a runner
  only through it. An arm is a fresh venv of the interpreter running the
  driver, checked against the package's `requires-python` floor first. It
  installs the exact pins of `tools/bench-requirements.txt` from a wheelhouse
  under the driver's cache, keyed by that file's SHA-256 and the interpreter
  tag, so a run needs the network only when the key is new; then the package
  with `--no-index --no-cache-dir --no-build-isolation` under an explicit
  `SETUPTOOLS_SCM_PRETEND_VERSION` (the release version for a release tag, a
  local `0.0.0+<identity>` otherwise). Every arm of mizu, pymizu and libmizu is
  a link-time-optimised build, so the three sets of records describe one build
  profile. `setup.py` pins `-flto` itself, and the adapter adds it to the
  compile and link lines anyway, for a release that predates the pin; it fails
  an arm whose extension compiled without it.
- The adapter removes ambient import-path, interpreter, compiler, linker, make,
  pip and search-path variables and the `PYMIZU_DEBUG`, `PYMIZU_TEST_HOOKS` and
  `PYMIZU_SANITIZE` profiles, fails an arm whose build log shows a debug, hook
  or sanitizer define, and forces `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and
  `VECLIB_MAXIMUM_THREADS` to 1 for every runner. The selftest reports the
  package and extension paths in the controller and one spawned worker
  (`module_paths` in `benchmarks/tasks.py`) and the adapter checks the
  installed version.
- `benchmarks/records/<id>.json` — one record file per platform, and the
  generated tables in `benchmarks/notes.md`. Only the driver writes either.
  `MANIFEST.in` prunes `benchmarks`, so neither reaches the sdist.

### Rules

- `ab` is the only regression check. It builds the base ref and the working
  tree as two fresh arms, pairs their invocations group by group and judges
  each selected row on an exact 99% interval against `--tau` (default 0.05).
  The guarantee is per row, not family-wise across the rows of a core run.
- Its exit code is the result's `status`: 0 passed, 1 regressed, 3 inconclusive
  at 40 pairs, 2 any build, harness or protocol error. Progress and diagnostics
  are on stderr; `--output` names the versioned result JSON.
- Every revision comparison that fits the mean-per-operation protocol uses
  `ab`. A one-off row is registered without the `core` tag and selected with
  `--row`. There is no arbitrary-command comparison mode.
- The report sections outside the registry (the map compute, scaling and skew
  rows, conversion and codec staging, task arguments, the foreign matrix
  rows, the frame rows, the frame-map shape comparison, the
  event-driven and executor rows),
  `mizu-stdlib-bench.py`, the `crosslang-*` scripts and every other
  unregistered workload are report-only. Their figures may illustrate a
  diagnostic discussion, but support no regression verdict and no durable
  before/after comparison claim.
- Deterministic allocation or operation counts are reported directly, never
  through a timing comparison.
- Stored cells are never quoted as verdicts, and values from different record
  runs are orientation only.
- Records and generated tables are written only by the driver; raw result paths
  are not cited in `benchmarks/notes.md`. Its Calibration section is edited by
  hand.
- A row is tagged `core` only after it passes an A/A run (`ab --base HEAD` on a
  clean tree, 20 pairs, default `--tau`) on the primary host and is comparable
  with the previous release. A row measuring an API absent from that release
  stays non-core through its first release, remains in the records and can be
  selected explicitly against a suitable base. It always sits in a
  probation-only group.
- Rows of a group may depend on each other's state, so `ab` fails with a
  harness error when any row of a selected row's group is `na` in one arm or in
  some invocations only.
- A pull request that makes a performance claim quotes the `ab` stdout table in
  its description, with every earlier result when the run was replicated. The
  release `ab` table goes in the description of the pull request that commits
  the release record. Changelog entries carry no numbers; their evidence is the
  pull request.
- Use `list` to discover rows. `ab` results and records carry the same
  `protocol`, `runner` and driver provenance; record rows keep their registry
  tags, which are provenance, not verdicts or current eligibility.
- Never automatically rerun `ab` until an inconclusive or regressed result
  passes. An explicit independent replication keeps and reports the earlier
  results and does not inherit the single-run error budget. Fix a harness error
  before rerunning.
- `ab` and `record` can outlast a foreground command limit: run them in the
  background, monitor the stderr progress and let them finish. On the primary
  host the default core run takes about 4.5 minutes when no group needs the
  second stage and about 8.5 when every group does; a group that needs it
  roughly doubles its share.
- `record` runs at a pushed `main`, on an unconfined host, with a clean working
  tree. A later record for another platform need not have `--latest` resolve to
  `HEAD`.
- Every record stores the driver's HEAD and exact source digest, so the libmizu
  checkout that supplies the driver may be on a branch or dirty. A change to
  the sampling or reduction rules bumps the driver's protocol number; the
  source digest is not a substitute.

### Release sequence

1. At a clean, pushed `main`, run `ab --base <previous release tag> --output
<path>` over the default core rows. This catches losses that accumulated below
`--tau` across the release's changes; the verdict is advisory.
2. Tag that exact `HEAD` commit as the release, with no source change in
between.
3. Run `record --minor <tag> --latest <tag> --release-ab <path>`. A patch
release (`0.x.y`) keeps `--minor` at the current `0.x.0` tag; a minor release
(`0.x.0`) names its own tag in both. The flag is the executable pre-record
check: the result must come from a clean candidate at `HEAD` over the default
core set under the same protocol, and the new tag must resolve to `HEAD`.
4. Review every `na` the command prints (one for an API the release has is a
harness bug), then run `lint`.
5. Commit the record and the regenerated notes together as a change of their
own, quoting the step 1 table in the pull request description.

### A new platform

A platform is one host. Its record file stores the CPU string and the OS family
of the host that wrote it, and only that host can update it. To add one from
scratch:

1. **Requirements.** macOS or Linux on a 64-bit machine. `git`, a C compiler,
   and a `python3` that meets `requires-python` and has the `venv` module: the
   interpreter that runs the driver is the one every arm is built for. The
   first build for an interpreter and platform downloads the pinned wheels of
   `tools/bench-requirements.txt` into the cache and needs the network once;
   later builds do not. Arms and results live under the user cache
   (`~/Library/Caches/mizu-bench` on macOS, `$XDG_CACHE_HOME/mizu-bench` or
   `~/.cache/mizu-bench` on Linux; `MIZU_BENCH_CACHE` overrides it), never in
   the checkout.
2. **Checkout.** Clone this repository at `main` with its release tags (`git
   fetch --tags`), and libmizu beside it as `../libmizu`. The sibling only
   supplies the driver and may sit on any branch. Leave nothing modified or
   untracked here. `record` refuses a dirty tree, a `HEAD` that is not local
   `main`, and a `main` that is not pushed.
3. **Host.** Mains power, no low-power mode, no other workload, and no
   `taskpolicy`, `nice` or batch scheduler in front of the command. On macOS
   `record` refuses a confined process and `ab` warns. Linux has no such read,
   so check the CPU governor and the power profile yourself.
4. **Registry.** `python3 ../libmizu/tools/bench.py list` must print every row.
   It proves the adapter and its toolchain work.
5. **A/A run.** `python3 ../libmizu/tools/bench.py ab --base HEAD --output
   <path>`, in the background. It builds two arms of the same commit and must
   end without a harness error (exit 2). A row that comes out inconclusive or
   regressed here describes the host, not the code: find what else is running,
   and report the table with the record. Do not rerun until it passes, and do
   not retag: `core` is decided on the primary host only.
6. **Platform id.** Lower-case letters, digits and hyphens, naming the machine
   and the OS family, for example `m4pro-macos`. It becomes the record's file
   name and the heading of its table. It stays bound to this host: `record`
   refuses the file on a host that reports another CPU or OS family.
7. **First record.** `python3 ../libmizu/tools/bench.py record --platform <id>
   --minor <tag> --latest <tag>`, in the background, with the two tags the
   other platforms' records hold (or, for the first platform, the current
   `0.x.0` tag and the latest release tag). Leave `--release-ab` out: it
   belongs to the release itself, and a later platform need not have the tag at
   `HEAD`. The command creates `benchmarks/records/<id>.json` and its table in
   `benchmarks/notes.md`.
8. **Review and commit.** Review every `na` the command prints, run `python3
   ../libmizu/tools/bench.py lint`, and commit the record and the notes
   together as a change of their own, quoting the A/A table in the pull request
   description.

From then on the platform is re-measured at each release: run the `record` step
of the release sequence on that host with `--platform <id>`, which is required
as soon as there is more than one record file. A new toolchain or OS version
needs no flag: the next `record` stores it.

## Versioning and extras

The version is tag-derived (`[tool.setuptools_scm]`, no hard-coded
string): building from the repo needs git metadata (all CI checkouts use
`fetch-depth: 0`), building from the sdist needs nothing (PKG-INFO).
`__version__` reads the installed metadata via `importlib.metadata`, with
a `PackageNotFoundError` fallback to `"0.0.0"`. Extras: `numpy` /
`cloudpickle` (runtime), `dev` (test/lint/typecheck toolchain, with torch
for the tensor tests; the lint leg installs the CPU wheel first so the
extra does not pull the CUDA build), `docs`
(the render deps; the great-docs toolchain is pinned separately in
`docs/requirements.txt`), `all` (self-referencing).

## Docs build

Docs: great-docs is pinned to a stable release in `docs/requirements.txt`.
The docs workflow and local builds install the toolchain with
`pip install -r docs/requirements.txt`, then the render dependencies with
`pip install -e ".[docs]"`. The
build puts `python/` on PYTHONPATH, so the render imports pymizu from the
source tree — the extension must be built in place (`pip install -e .`, or
`python setup.py build_ext --inplace` after `pip install setuptools`); a
stale in-place `.so` fails the render with an ImportError against the
current `__init__.py`. Rendering executes the guide examples (they spawn
real channel/pool processes), so the render environment additionally needs
numpy, cloudpickle, and jupyter; the interop page is static (it needs R +
mizu). A cell's displayed value must be a top-level expression —
capture results inside `with Pool.create(...)` blocks and echo after.

## CI

`.github/workflows/ci.yml`: a lint leg (ruff check + `ruff format
--check` + pyrefly, with numpy/cloudpickle/pyarrow/polars installed so
the optional paths typecheck), a standalone vendor-integrity leg needing no
sibling checkout, a combined debug + hooks full-suite leg, a `torch` leg
(the other legs install no torch, so the torch cases of
`tests/test_tensor.py` skip in them; this one installs the CPU wheel from
PyTorch's index and runs the tensor and interop tests), an sdist leg (the
sdist must carry the vendored C core and build standalone), and a build matrix
— ubuntu 3.12/3.15, macos 3.14/3.15, windows 3.13/3.15 — that installs, runs
an import smoke, and measures coverage (codecov upload from ubuntu
only). A separate `c-coverage` leg builds the binding C sources with clang
instrumentation and uploads an lcov report; `c-sanitizers` runs the full suite
under clang ASan/UBSan with debug assertions and deterministic hook objects.
All checkouts use
`fetch-depth: 0`
so setuptools_scm sees the tags. Windows legs add
the preinstalled LLVM to PATH for clang-cl. Linux legs run the
cross-language R tests only when the `CROSSLANG_PAT` secret is set (mizu
is a private repo; without it the steps skip and the tests probe-skip). They
install mizu's same-named branch when it exists, falling back to `main`.

`.github/workflows/docs.yml`: on pushes to main, installs the toolchain from
`docs/requirements.txt` and the package editable with the `docs` extra,
runs `great-docs build`, and publishes `docs/_site` to
GitHub Pages via the gh-pages branch (Pages must be enabled on the repo;
the custom domain lives in the repo's Pages settings, canonical URLs come
from `site_url` + `seo.canonical.base_url` in `docs/great-docs.yml`).

`.github/workflows/publish.yml`: the release build. A `v*` tag push
builds the sdist (twine-checked) and the wheels, then uploads them to
PyPI through trusted publishing (the `pypi` environment, `id-token:
write`, no stored token; the publisher must be registered on PyPI for
this workflow and environment before the first tag). `workflow_dispatch`
builds the same matrix and skips the upload, for validating before
tagging. The wheel selection lives in pyproject.toml's
`[tool.cibuildwheel]`: cp312 through cp315, GIL builds only, on
manylinux x86_64/aarch64, macOS arm64/x86_64 and Windows amd64/arm64
(musllinux, i686, win32, PyPy and free-threaded are out). Every wheel
runs `tools/smoke_wheel.py` from a temporary directory, so the import
and a pool round trip come from the installed wheel alone. An x86_64
override inherits the base macOS environment and pins
`MACOSX_DEPLOYMENT_TARGET` to 10.15, the parker's ulock
opcode floor: cibuildwheel's own default is 10.13 for cp312-cp313 on
x86_64, which would tag those wheels installable on systems where the
park loop spins (arm64's floor is 11.0 already, and a lower value there
only draws a bump warning). The Windows clang-cl PATH entry goes through
cibuildwheel's `environment`, which evaluates the value as double-quoted
bash: the backslashes are doubled or they are stripped; the arm64 runner
image installs LLVM at the same path. The default Linux image is
manylinux_2_28, whose glibc 2.28 headers predate `MADV_POPULATE_WRITE`
(2.35) and `MADV_COLLAPSE` (2.37); the core fallback-defines both in
internal.h (fixed kernel ABI codes, support probed at run time), so the
wheels compile the same Linux reservation and huge-folio paths as a
source build on a current distro.

publish.yml's actions are pinned to commit SHAs with the version in a
trailing comment (its publish jobs hold the PyPI OIDC token, so a moved
tag there would be a supply-chain compromise); ci.yml and docs.yml ride
the sliding major tags. `.github/dependabot.yml` bumps both forms in one
grouped monthly PR. The sdist is setuptools_scm's tracked-file set
narrowed by MANIFEST.in to the package, its tests and tools (agent notes,
CI, pre-commit and coverage config, the Makefile, the docs sources, the
agent skill and the benchmarks stay checkout-only).
