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
use separate object directories; a profile stamp forces relinking when the
shared final extension changes profile. Controlled Linux profiles all define
`_GNU_SOURCE`; clang-cl release defines `NDEBUG`. `PYMIZU_ASSERT` lives in
`src/pymizu_assert.h`: under `MIZU_DEBUG` it aborts with file and line, and
otherwise its expression is not evaluated. Use it instead of ordinary C
`assert` in binding sources. `test_hooks.c` and every injector call site /
registration compile only into hook objects. `make test-hooks` puts the
in-place `python/` package on `PYTHONPATH` (the `.venv` install is
non-editable) and covers the task wrapper / result allocation failures, the
`r_attrs` observer, the real pool reservation rewrite, and release assertion
no-evaluation. `make test-debug-hooks` runs the full suite against combined
debug + hook objects, including the aborting assertion probe.
`Pool.dump()["tasks"][*]["waiter"]` is the stale-announce oracle.
`make check-release-hooks` forces release restoration and rejects every
injector, stop-hook, view-protection hook, test-only Arrow, and debug
assertion symbol while requiring production `mizu_arrow_write`. `tools/test-sanitize.sh` builds every
binding and vendored TU with debug assertions, hooks, and clang ASan/UBSan,
then runs the full suite with spawned processes inheriting the runtime;
CPython leak detection stays off. Set `PYMIZU_SAN_TEST_TARGET` for a focused
canary (CI runs the full suite). Rebuild release before any benchmark.

## Versioning and extras

The version is tag-derived (`[tool.setuptools_scm]`, no hard-coded
string): building from the repo needs git metadata (all CI checkouts use
`fetch-depth: 0`), building from the sdist needs nothing (PKG-INFO).
`__version__` reads the installed metadata via `importlib.metadata`, with
a `PackageNotFoundError` fallback to `"0.0.0"`. Extras: `numpy` /
`cloudpickle` (runtime), `dev` (test/lint/typecheck toolchain), `docs`
(the render deps only — great-docs itself comes from git main, see the Docs
note), `all` (self-referencing).

## Docs build

Docs: great-docs is installed from git main (unreleased; 0.17.0 lacks
repo-root config discovery, so the install floats `@main` rather than a
release pin). The docs workflow and local builds install the toolchain with
`pip install -r docs/requirements.txt`, then the render dependencies with
`pip install -e ".[docs]"`; pin a release in that requirements file once one
has the discovery, as a direct reference blocks PyPI uploads. A local install goes stale against main
silently — compare the installed commit in site-packages' `direct_url.json`
with `git ls-remote` before a render. The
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
sibling checkout, a combined debug + hooks full-suite leg, an sdist leg (the
sdist must carry the vendored C core and build standalone), and a build matrix
— ubuntu 3.11/3.14/3.15, macos 3.12/3.15, windows 3.13/3.15 — that installs, runs
an import smoke, and measures coverage (codecov upload from ubuntu
only). A separate `c-coverage` leg builds the binding C sources with clang
instrumentation and uploads an lcov report; `c-sanitizers` runs the full suite
under clang ASan/UBSan with debug assertions and deterministic hook objects.
All checkouts use
`fetch-depth: 0`
so setuptools_scm sees the tags. Windows legs add
the preinstalled LLVM to PATH for clang-cl. Linux legs run the
cross-language R tests only when the `CROSSLANG_PAT` secret is set (mizu
is a private repo; without it the steps skip and the tests probe-skip).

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
`[tool.cibuildwheel]`: cp311 through cp315, GIL builds only, on
manylinux x86_64/aarch64, macOS arm64/x86_64 and Windows amd64/arm64
(musllinux, i686, win32, PyPy and free-threaded are out). Every wheel
runs `tools/smoke_wheel.py` from a temporary directory, so the import
and a pool round trip come from the installed wheel alone. An x86_64
override inherits the base macOS environment and pins
`MACOSX_DEPLOYMENT_TARGET` to 10.15, the parker's ulock
opcode floor: cibuildwheel's own default is 10.13 for cp311-cp313 on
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
