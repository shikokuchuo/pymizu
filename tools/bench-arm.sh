#!/bin/sh
# The arm adapter for the managed benchmark driver (../libmizu/tools/bench.py).
# The driver never runs a runner path itself: every call comes through here,
# so this file owns the installation and the environment of each runner.
#
#   tools/bench-arm.sh list
#   tools/bench-arm.sh build <source-dir> <arm-dir>
#   tools/bench-arm.sh run <arm-dir> <runner-arguments...>
#
# An arm is a fresh venv of the interpreter running the driver
# (MIZU_BENCH_PYTHON), holding the pinned tools of
# tools/bench-requirements.txt and one release build of <source-dir> with
# link-time optimisation, as in every arm of mizu and libmizu. The
# runner (benchmarks/mizu-bench.py) and its task callables always come from
# this working tree, never from the arm.

set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
runner=$root/benchmarks/mizu-bench.py
requirements=$root/tools/bench-requirements.txt
python=${MIZU_BENCH_PYTHON:-python3}
jobs=4

usage() {
  echo "usage: bench-arm.sh list | build <source-dir> <arm-dir> |" \
    "run <arm-dir> <runner-arguments...>" >&2
  exit 2
}

# Nothing ambient may alter an arm or a runner: import paths, interpreter
# switches, compiler and linker overrides, search paths, make flags, pip
# configuration and the package's debug, hook and sanitizer profiles.
pin_environment() {
  unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE PYTHONSTARTUP PYTHONUSERBASE \
    PYTHONINSPECT PYTHONDEVMODE VIRTUAL_ENV CC CXX LDSHARED CFLAGS CPPFLAGS \
    CXXFLAGS LDFLAGS ARCHFLAGS MAKEFLAGS MFLAGS MAKELEVEL CPATH \
    C_INCLUDE_PATH LIBRARY_PATH PYMIZU_DEBUG PYMIZU_TEST_HOOKS \
    PYMIZU_SANITIZE PIP_CONFIG_FILE PIP_INDEX_URL PIP_EXTRA_INDEX_URL \
    PIP_FIND_LINKS PIP_NO_INDEX PIP_TARGET PIP_PREFIX PIP_USER \
    DIST_EXTRA_CONFIG SETUPTOOLS_SCM_PRETEND_VERSION
  export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
  # numpy is array plumbing here, never BLAS: an idle BLAS pool spinning
  # at 100% contends with the measured processes
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
}

[ $# -ge 1 ] || usage
verb=$1
shift

case $verb in
list)
  [ $# -eq 0 ] || usage
  pin_environment
  exec "$python" -I "$runner" --list
  ;;

build)
  [ $# -eq 2 ] || usage
  src=$1
  arm=$2
  pin_environment
  # stop before building when the interpreter is older than the package
  # supports, naming it
  "$python" -I - "$src/pyproject.toml" <<'PY'
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
need = re.search(r'requires-python\s*=\s*">=\s*(\d+)\.(\d+)', text)
if need is None:
    sys.exit("bench-arm.sh: no requires-python floor in pyproject.toml")
floor = (int(need.group(1)), int(need.group(2)))
if sys.version_info[:2] < floor:
    sys.exit(
        "bench-arm.sh: %s is Python %d.%d.%d, older than the package's "
        "requires-python >=%d.%d: run the driver with a newer interpreter"
        % ((sys.executable,) + tuple(sys.version_info[:3]) + floor)
    )
PY
  "$python" -I -m venv "$arm/venv"
  py=$arm/venv/bin/python

  # The wheelhouse survives run cleanup: it is keyed, not per run.
  key=$("$py" -I -c 'import hashlib, sys, sysconfig
digest = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()[:16]
print("%s-cp%d%d-%s" % ((digest,) + tuple(sys.version_info[:2])
      + (sysconfig.get_platform(),)))' "$requirements")
  wheels=${MIZU_BENCH_CACHE:?bench-arm.sh: MIZU_BENCH_CACHE is not set}/wheelhouse/$key
  if [ ! -f "$wheels/.complete" ]; then
    mkdir -p "$wheels"
    "$py" -m pip download --quiet --only-binary=:all: --no-deps \
      --dest "$wheels" -r "$requirements" >&2
    touch "$wheels/.complete"
  fi
  "$py" -m pip install --quiet --no-index --find-links "$wheels" \
    -r "$requirements" >&2

  # An explicit PEP 440 version: the release version for a release tag, a
  # local version naming the source otherwise. The scratch source has no
  # Git metadata to derive one from.
  ref=${MIZU_BENCH_SOURCE_REF:-}
  ident=$(printf '%s' "${MIZU_BENCH_SOURCE_ID:-unknown}" | cut -c1-12)
  case $ref in
  v[0-9]*.[0-9]*) version=${ref#v} ;;
  *) version=0.0.0+$ident ;;
  esac
  printf '%s\n' "$version" > "$arm/version"
  printf '[build_ext]\nparallel = %s\n' "$jobs" > "$arm/build.cfg"
  # -flto on both lines whatever the source's own setup.py asks for: a
  # release that predates its LTO pin is still built like the others. An
  # environment CFLAGS replaces the interpreter's, so it carries them.
  base=$("$py" -I -c 'import sysconfig
print(sysconfig.get_config_var("CFLAGS") or "")')
  CFLAGS="$base -flto" LDFLAGS=-flto \
    DIST_EXTRA_CONFIG=$arm/build.cfg SETUPTOOLS_SCM_PRETEND_VERSION=$version \
    "$py" -m pip install --no-index --no-cache-dir --no-build-isolation \
    --no-deps -v "$src" > "$arm/build.log" 2>&1 || {
    cat "$arm/build.log" >&2
    exit 1
  }
  if grep -q -e 'MIZU_DEBUG' -e 'MIZU_TEST_HOOKS' -e '-fsanitize' \
    "$arm/build.log"; then
    echo "bench-arm.sh: the arm did not build at the release profile" >&2
    exit 1
  fi
  "$py" -I - "$arm" <<'PY'
import json, re, subprocess, sys, sysconfig
from importlib import metadata

arm = sys.argv[1]
# the optimisation and LTO flags the extension was really compiled with
flags = "unknown"
for line in open(arm + "/build.log", encoding="utf-8", errors="replace"):
    if "_pymizu.c" in line and " -c " in line:
        found = re.findall(r"(?<= )-(?:O\w+|flto(?:=\w+)?)(?= |$)", line)
        flags = " ".join(dict.fromkeys(found)) or "unknown"
        break
if "-flto" not in flags.split():
    sys.exit("bench-arm.sh: the extension did not compile with -flto")
cc = (sysconfig.get_config_var("CC") or "cc").split()[0]
banner = subprocess.run(
    [cc, "--version"], capture_output=True, text=True
).stdout.splitlines()[0]
# "Apple clang version 21.0.0 (clang-2100)", "gcc (Ubuntu 13.3.0) 13.3.0"
compiler = re.sub(r" *\([^)]*\)", "", banner.replace(" version", ""))
tools = ("numpy", "setuptools", "setuptools-scm", "pip")
json.dump(
    {
        "language": "Python %d.%d.%d" % tuple(sys.version_info[:3]),
        "compiler": compiler,
        "flags": flags,
        "dependencies": {name: metadata.version(name) for name in tools},
        "interpreter": sys._base_executable,
        "pymizu": metadata.version("pymizu"),
    },
    open(arm + "/toolchain.json", "w"),
)
PY
  ;;

run)
  [ $# -ge 2 ] || usage
  arm=$1
  shift
  pin_environment
  if [ "$*" = "--selftest" ]; then
    # the installed distribution must be the version this arm was built as
    report=$("$arm/venv/bin/python" "$runner" --selftest)
    printf '%s\n' "$report"
    version=$(cat "$arm/version")
    case $report in
    *"\"version\": \"$version\""*) exit 0 ;;
    esac
    echo "bench-arm.sh: the arm does not report version $version" >&2
    exit 1
  fi
  exec "$arm/venv/bin/python" "$runner" "$@"
  ;;

*)
  usage
  ;;
esac
