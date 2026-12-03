#!/usr/bin/env bash
# Build every binding and vendored C TU with clang ASan+UBSan, then run the
# full suite (including MIZU_TEST_HOOKS cases). Linux is the supported lane:
# CPython needs the ASan runtime preloaded, and spawned workers inherit it.
set -euo pipefail

if [[ $(uname -s) != Linux ]]; then
  echo 'pymizu sanitizer lane requires Linux clang' >&2
  exit 2
fi

root=$(cd "$(dirname "$0")/.." && pwd)
export CC=${CC:-clang}
export PYMIZU_SANITIZE=${PYMIZU_SANITIZE:-address,undefined}
export PYMIZU_DEBUG=1
export PYMIZU_TEST_HOOKS=1
export PYTHONPATH="$root/python:$root${PYTHONPATH:+:$PYTHONPATH}"

machine=$(uname -m)
case "$machine" in
  x86_64|aarch64) ;;
  *) echo "unsupported sanitizer architecture: $machine" >&2; exit 2 ;;
esac
runtime=$($CC -print-file-name="libclang_rt.asan-$machine.so")
if [[ ! -f $runtime ]]; then
  echo "clang ASan runtime not found: $runtime" >&2
  exit 2
fi
python "$root/setup.py" build_ext --inplace --force
# Isolation tests replace PYTHONPATH in subprocesses; keep the instrumented
# package importable there and in their spawned workers.
python -m pip install -e "$root" --no-build-isolation

export LD_PRELOAD="$runtime${LD_PRELOAD:+:$LD_PRELOAD}"
export ASAN_OPTIONS=${ASAN_OPTIONS:-detect_leaks=0:abort_on_error=1}
export UBSAN_OPTIONS=${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}
# Optional focused canary target; CI leaves this unset for the full suite.
python -m pytest "${PYMIZU_SAN_TEST_TARGET:-$root/tests/}"
