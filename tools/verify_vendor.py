#!/usr/bin/env python3
"""Verify generated libmizu files against VENDOR without regenerating them."""

import hashlib
import re
import sys
from pathlib import Path, PurePosixPath

_DIGEST = re.compile(r"^([0-9a-f]{64})  (.+)$")


def verify(manifest):
    manifest = manifest.resolve()
    lines = manifest.read_text(encoding="utf-8").splitlines()
    base_line = next(
        (line for line in lines if line.startswith("base: ")), None
    )
    if base_line is None:
        return [f"{manifest}: missing base record"]
    root = (manifest.parent / base_line.removeprefix("base: ")).resolve()
    records = {}
    errors = []
    for line in lines:
        match = _DIGEST.match(line)
        if match is None:
            continue
        digest, name = match.groups()
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or name in records:
            errors.append(f"unsafe or duplicate manifest path: {name}")
            continue
        records[name] = digest
    if not records:
        errors.append("manifest contains no file digests")
    for name, expected in records.items():
        path = root.joinpath(*PurePosixPath(name).parts)
        if not path.is_file():
            errors.append(f"missing vendored file: {name}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            errors.append(f"modified vendored file: {name}")
    generated = (
        manifest.parent,
        root / "tests" / "interop-corpus",
    )
    for directory in generated:
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if not path.is_file() or path == manifest:
                continue
            name = path.relative_to(root).as_posix()
            if name not in records:
                errors.append(f"unrecorded generated file: {name}")
    return errors


def main():
    default = Path(__file__).resolve().parents[1] / "src/vendor/libmizu/VENDOR"
    manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    if len(sys.argv) > 2:
        print("usage: verify_vendor.py [VENDOR]", file=sys.stderr)
        return 2
    try:
        errors = verify(manifest)
    except (OSError, UnicodeError) as exc:
        print(f"vendor verification failed: {exc}", file=sys.stderr)
        return 1
    if errors:
        for error in errors:
            print(f"vendor verification failed: {error}", file=sys.stderr)
        return 1
    print(f"vendor integrity OK: {manifest.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
