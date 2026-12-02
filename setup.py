"""Build wiring for pymizu.

The extension compiles the vendored libmizu core sources (PyPI-style
self-containment — no system libmizu is required or consulted). The vendored
TUs need no defines: MIZU_API defaults to empty under static linkage.

Windows builds force clang-cl: MSVC's C11 atomics are unsupported, and
setuptools' msvc backend resolves cl.exe itself, ignoring CC — so the
override goes through build_ext, not the environment.

PYMIZU_TEST_HOOKS=1 adds the deterministic fault-injection TU and call sites.
PYMIZU_SANITIZE=address,undefined selects the clang sanitizer profile. Each
profile gets its own object directory; release remains the default.
"""

import glob
import os

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

TEST_HOOKS = os.environ.get("PYMIZU_TEST_HOOKS") == "1"
SANITIZE = os.environ.get("PYMIZU_SANITIZE", "")
PROFILE = "test-hooks" if TEST_HOOKS else "release"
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
        self.build_temp = os.path.join(self.build_temp, PROFILE)
        # Every profile writes the same final extension. Setuptools checks that
        # file before the profile-specific objects, so a profile switch must
        # not reuse another profile's shared object.
        self.force = True

    def build_extensions(self):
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


core_sources = sorted(glob.glob("src/vendor/libmizu/*.c"))
binding_sources = [
    "src/_pymizu.c",
    "src/map.c",
    "src/interop.c",
    "src/interop_frame.c",
    "src/shmframe.c",
    "src/layout.c",
]
if TEST_HOOKS:
    binding_sources.append("src/test_hooks.c")

if os.name == "nt":
    compile_args = ["/clang:-O3", "/clang:-flto=thin"]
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
        "-DNDEBUG",
        "-fvisibility=hidden",
        "-flto",
    ]
    link_args = ["-pthread", "-flto"]
if TEST_HOOKS:
    compile_args.append(
        "/DMIZU_TEST_HOOKS" if os.name == "nt" else "-DMIZU_TEST_HOOKS"
    )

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
