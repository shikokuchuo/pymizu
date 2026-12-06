import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SCRIPT = TOOLS / "vendor-libmizu.sh"
VERIFIER = TOOLS / "verify_vendor.py"


def bash_executable():
    if os.name != "nt":
        return "bash"
    git = shutil.which("git")
    if git is not None:
        for parent in Path(git).resolve().parents:
            candidate = parent / "bin" / "bash.exe"
            if candidate.is_file():
                return str(candidate)
    raise unittest.SkipTest("Git Bash is not available")


BASH = bash_executable()


class VendorLibmizuTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(
            dir=os.environ.get("PA_SCRATCH_DIR")
        )
        base = Path(self.temp.name)
        self.package = base / "package"
        self.upstream = base / "upstream"
        (self.package / "tools").mkdir(parents=True)
        shutil.copy2(SCRIPT, self.package / "tools" / SCRIPT.name)
        shutil.copy2(VERIFIER, self.package / "tools" / VERIFIER.name)
        files = {
            "include/mizu.h": "/* public */\n",
            "include/mizu_ext.h": "/* ext */\n",
            "src/internal.h": "/* internal */\n",
            "src/mizu_attr.h": "/* attributes */\n",
            "src/core.c": "int core(void) { return 0; }\n",
            "tests/interop/cases.txt": "case-one\n",
            "tests/interop/corpus.txt": "corpus-one\n",
            "tests/interop/attribute-shapes.txt": "attribute-shapes-one\n",
            "tests/interop/layout.txt": "layout-one\n",
            "tests/interop/policy-parity.txt": "policy-one\n",
        }
        for name, contents in files.items():
            path = self.upstream / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
        self.git("init", "-q", ".")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "fixture")
        self.ref = self.git("rev-parse", "HEAD").stdout.strip()

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.upstream), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    def vendor(self, ref=None, allow_dirty=False):
        env = os.environ.copy()
        env["LIBMIZU_SRC"] = self.upstream.as_posix()
        if allow_dirty:
            env["LIBMIZU_ALLOW_DIRTY"] = "1"
        return subprocess.run(
            [
                BASH,
                (self.package / "tools" / SCRIPT.name).as_posix(),
                ref or self.ref,
            ],
            env=env,
            capture_output=True,
            text=True,
        )

    def manifest(self):
        return (self.package / "src/vendor/libmizu/VENDOR").read_text()

    def verify(self, cwd=None):
        return subprocess.run(
            [
                sys.executable,
                (self.package / "tools" / VERIFIER.name).as_posix(),
            ],
            cwd=cwd or self.package,
            capture_output=True,
            text=True,
        )

    def test_clean_checkout_records_fixture_digests(self):
        result = self.vendor()
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = self.manifest()
        for name in (
            "cases.txt",
            "corpus.txt",
            "attribute-shapes.txt",
            "layout.txt",
            "policy-parity.txt",
        ):
            contents = (self.upstream / "tests/interop" / name).read_bytes()
            digest = hashlib.sha256(contents).hexdigest()
            self.assertIn(f"{digest}  tests/interop-corpus/{name}", manifest)
            self.assertEqual(
                (self.package / "tests/interop-corpus" / name).read_bytes(),
                contents,
            )

    def test_local_checkout_must_match_requested_ref(self):
        (self.upstream / "src/core.c").write_text(
            "int core(void) { return 1; }\n"
        )
        self.git("add", ".")
        self.git("commit", "-q", "-m", "advance")
        result = self.vendor()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not", result.stderr)
        self.assertIn(self.ref, result.stderr)
        self.assertFalse((self.package / "src/vendor/libmizu/VENDOR").exists())

    def test_dirty_checkout_requires_explicit_opt_in(self):
        (self.upstream / "tests/interop/cases.txt").write_text("case-two\n")
        result = self.vendor()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("dirty", result.stderr)
        self.assertFalse((self.package / "src/vendor/libmizu/VENDOR").exists())

        result = self.vendor(allow_dirty=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"commit: {self.ref}-dirty", self.manifest())
        first = self.manifest()
        self.assertEqual(
            (self.package / "tests/interop-corpus/cases.txt").read_text(),
            "case-two\n",
        )
        (self.upstream / "tests/interop/cases.txt").write_text("case-three\n")
        result = self.vendor(allow_dirty=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        second = self.manifest()
        self.assertNotEqual(
            next(
                line
                for line in first.splitlines()
                if line.startswith("commit:")
            ),
            next(
                line
                for line in second.splitlines()
                if line.startswith("commit:")
            ),
        )

    def test_verifier_accepts_manifest_from_outside_package_cwd(self):
        result = self.vendor()
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.verify(cwd=self.upstream)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("vendor integrity OK", result.stdout)

    def test_verifier_rejects_modified_file(self):
        self.assertEqual(self.vendor().returncode, 0)
        (self.package / "src/vendor/libmizu/core.c").write_text("tampered\n")
        result = self.verify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("modified vendored file", result.stderr)
        self.assertIn("src/vendor/libmizu/core.c", result.stderr)

    def test_verifier_rejects_missing_file(self):
        self.assertEqual(self.vendor().returncode, 0)
        (self.package / "tests/interop-corpus/corpus.txt").unlink()
        result = self.verify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing vendored file", result.stderr)
        self.assertIn("tests/interop-corpus/corpus.txt", result.stderr)

    def test_verifier_rejects_unrecorded_generated_file(self):
        self.assertEqual(self.vendor().returncode, 0)
        (self.package / "src/vendor/libmizu/extra.c").write_text("extra\n")
        result = self.verify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unrecorded generated file", result.stderr)
        self.assertIn("src/vendor/libmizu/extra.c", result.stderr)


if __name__ == "__main__":
    unittest.main()
