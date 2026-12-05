"""Safety and behavior tests for the public source snapshot exporter."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "release-tooling" / "export_public_snapshot.py"
SPEC = importlib.util.spec_from_file_location("release_exporter", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load exporter module from {SCRIPT}")
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


class ExportPublicSnapshotTests(unittest.TestCase):
    def test_exports_allowlist_to_fresh_external_directory_without_private_data(self):
        scratch = Path.home() / "AppData" / "Local" / "hermes" / "cache" / "scratch"
        with tempfile.TemporaryDirectory(prefix="release-export-test-", dir=scratch) as tmp:
            destination = Path(tmp) / "public-snapshot"
            result = exporter.export_snapshot(REPO, destination)

            self.assertTrue((destination / "PUBLIC_RELEASE_MANIFEST.json").is_file())
            self.assertTrue((destination / "requirements-linux-py312.lock.txt").is_file())
            self.assertTrue((destination / "src" / "diagnostics" / "rule_evaluator.py").is_file())
            self.assertFalse((destination / ".git").exists())
            self.assertFalse((destination / "data").exists())
            self.assertFalse(any(destination.rglob("*.joblib")))
            self.assertFalse(any(destination.rglob("*.parquet")))
            self.assertFalse(any(destination.rglob(".env")))

            generated = json.loads((destination / "PUBLIC_RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
            expected = set(exporter.load_manifest(REPO / exporter.MANIFEST_RELATIVE)["include"])
            self.assertEqual({entry["path"] for entry in generated["files"]}, expected)
            self.assertEqual(result["file_count"], len(expected))
            self.assertEqual(generated["python_dependency_lock"]["filename"], "requirements-linux-py312.lock.txt")

    def test_refuses_destination_inside_repository_without_creating_it(self):
        destination = REPO / "release-snapshot-test-must-not-exist"
        self.addCleanup(lambda: destination.rmdir() if destination.exists() else None)
        with self.assertRaises(exporter.ExportError):
            exporter.export_snapshot(REPO, destination)
        self.assertFalse(destination.exists())

    def test_refuses_existing_destination_without_overwriting_contents(self):
        scratch = Path.home() / "AppData" / "Local" / "hermes" / "cache" / "scratch"
        with tempfile.TemporaryDirectory(prefix="release-export-test-", dir=scratch) as tmp:
            destination = Path(tmp) / "already-there"
            destination.mkdir()
            marker = destination / "keep.txt"
            marker.write_text("preserve", encoding="utf-8")
            with self.assertRaises(exporter.ExportError):
                exporter.export_snapshot(REPO, destination)
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
