"""Build wiring for pymizu.

The extension compiles the vendored libmizu core sources (PyPI-style
self-containment — no system libmizu is required or consulted). The vendored
TUs need no defines: MIZU_API defaults to empty under static linkage.

Windows builds force clang-cl: MSVC's C11 atomics are unsupported, and
setuptools' msvc backend resolves cl.exe itself, ignoring CC — so the
override goes through build_ext, not the environment.

PYMIZU_DEBUG=1 enables binding and core assertions. PYMIZU_TEST_HOOKS=1 adds
the deterministic fault-injection TU and call sites. PYMIZU_SANITIZE=
address,undefined selects the clang sanitizer profile. The profiles compose;
each gets its own object directory, and release remains the default.
"""

import glob
import hashlib
import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

DEBUG = os.environ.get("PYMIZU_DEBUG") == "1"
TEST_HOOKS = os.environ.get("PYMIZU_TEST_HOOKS") == "1"
SANITIZE = os.environ.get("PYMIZU_SANITIZE", "")
PROFILE = "debug" if DEBUG else "release"
if TEST_HOOKS:
    PROFILE = ("debug-" if DEBUG else "") + "test-hooks"
if SANITIZE:
    PROFILE += "-san-" + SANITIZE.replace(",", "-")


def _find_on_path(exe):
    """Return the absolute path of exe on PATH, or exe unchanged."""
    for d in os.environ.get("PATH", "").split(os.pathsep):
        cand = os.path.join(d, exe)
        if os.path.isfile(cand):
            return cand
    return exe


class build_ext_mizu(build_ext):
    def finalize_options(self):
        super().finalize_options()
        self.profile_stamp_dir = self.build_temp
        self.build_temp = os.path.join(self.build_temp, PROFILE)

    def _profile_stamp(self, ext):
        output = os.path.abspath(self.get_ext_fullpath(ext.name))
        key = hashlib.sha256(output.encode("utf-8")).hexdigest()
        return os.path.join(self.profile_stamp_dir, f".pymizu-{key}-profile")

    def build_extensions(self):
        stamps = [self._profile_stamp(ext) for ext in self.extensions]
        # Profiles share the final extension, which setuptools would otherwise
        # consider up to date without regard to the profile that produced it.
        if not self.force:
            for stamp in stamps:
                try:
                    with open(stamp, encoding="ascii") as f:
                        previous = f.read()
                except FileNotFoundError:
                    previous = None
                if previous != PROFILE + "\n":
                    self.force = True
                    break
        if os.name == "nt":
            if SANITIZE:
                raise RuntimeError(
                    "PYMIZU_SANITIZE is supported with Unix clang"
                )
            # initialize() sets compiler.cc from the Visual Studio environment,
            # and compile() initializes only once, so the replacement sticks.
            # /GL (whole-program optimization) is cl.exe-specific: thin LTO
            # comes from /clang:-flto=thin instead, whose bitcode link.exe
            # cannot consume — link with lld-link (ships next to clang-cl).
            self.compiler.initialize(self.plat_name)
            self.compiler.cc = _find_on_path("clang-cl.exe")
            self.compiler.linker = _find_on_path("lld-link.exe")
            self.compiler.compile_options = [
                o for o in self.compiler.compile_options if o != "/GL"
            ]
        super().build_extensions()
        for stamp in stamps:
            os.makedirs(os.path.dirname(stamp), exist_ok=True)
            with open(stamp, "w", encoding="ascii") as f:
                f.write(PROFILE + "\n")


core_sources = sorted(glob.glob("src/vendor/libmizu/*.c"))
binding_sources = [
    "src/_pymizu.c",
    "src/map.c",
    "src/interop.c",
    "src/interop_frame.c",
    "src/shmframe.c",
    "src/layout.c",
    "src/tensor.c",
]
if TEST_HOOKS:
    binding_sources.append("src/test_hooks.c")

if os.name == "nt":
    compile_args = ["/clang:-O3", "/clang:-flto=thin"]
    if not DEBUG:
        compile_args.append("/DNDEBUG")
    link_args = []
elif SANITIZE:
    compile_args = [
        "-std=c11",
        "-pthread",
        "-O1",
        "-g",
        "-fno-omit-frame-pointer",
        "-fvisibility=hidden",
        f"-fsanitize={SANITIZE}",
        "-shared-libasan",
    ]
    link_args = ["-pthread", f"-fsanitize={SANITIZE}", "-shared-libasan"]
else:
    compile_args = [
        "-std=c11",
        "-pthread",
        "-O3",
        "-fvisibility=hidden",
    ]
    link_args = ["-pthread"]
    if not DEBUG:
        compile_args.extend(["-DNDEBUG", "-flto"])
        link_args.append("-flto")
if DEBUG:
    compile_args.append("/DMIZU_DEBUG" if os.name == "nt" else "-DMIZU_DEBUG")
if TEST_HOOKS:
    compile_args.append(
        "/DMIZU_TEST_HOOKS" if os.name == "nt" else "-DMIZU_TEST_HOOKS"
    )
if sys.platform.startswith("linux"):
    compile_args.append("-D_GNU_SOURCE")

ext_modules = [
    Extension(
        "pymizu._pymizu",
        sources=binding_sources + core_sources,
        include_dirs=["src/vendor/libmizu"],
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )
]

setup(ext_modules=ext_modules, cmdclass={"build_ext": build_ext_mizu})
