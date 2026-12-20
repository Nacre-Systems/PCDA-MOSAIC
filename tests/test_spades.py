"""No scientific inputs or engine dependencies. Exercise release gates on synthetic records."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reproducibility import integrity, runner


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "any-directory-name"
        self.root.mkdir()
        self.out = self.base / "report"

    def test_inventory_pin_matches_guide(self):
        self.assertRegex(integrity.SPADES_SHA, r"^[0-9a-f]{64}$")
        guide = Path(integrity.__file__).with_name("README.md").read_text(encoding="utf-8")
        self.assertIn(integrity.SPADES_SHA, guide)

    def test_map_path_and_version(self):
        folder = self.root / integrity.PROVENANCE
        folder.mkdir(parents=True)
        version = self.root / "VERSION"
        version.write_text("1.0.0\n")
        path = folder / "source-to-spades.csv"
        path.write_text("source,spades_path\ncore,records/file\n")
        self.assertEqual(
            integrity.source_rows(self.root), [{"source": "core", "spades_path": "records/file"}]
        )
        version.write_text("1.0.1\n")
        with self.assertRaisesRegex(ValueError, "Unknown dataset version"):
            integrity.source_rows(self.root)

    def test_wrong_destination_column_fails(self):
        folder = self.root / integrity.PROVENANCE
        folder.mkdir(parents=True)
        (self.root / "VERSION").write_text("1.0.0\n")
        (folder / "source-to-spades.csv").write_text("source,path\ncore,records/file\n")
        with self.assertRaisesRegex(ValueError, "spades_path"):
            integrity.source_rows(self.root)

    def test_unknown_dataset_rejected_before_replay(self):
        for version in ("0.9.0", "1.0.1", None):
            info = {"release": version, "release_integrity": "PASS", "document_changes": {}}
            out = self.base / str(version)
            with self.subTest(version=version), patch.object(runner, "audit", return_value=info):
                with self.assertRaisesRegex(ValueError, "Unknown dataset version"):
                    runner.verify(self.root, out)
                self.assertEqual(integrity.read(out / "verification.json")["status"], "FAIL")

    def test_reference_environment(self):
        expected = dict(python="a", numpy="b", scipy="c", platform="d", architecture="e")
        runner.check_environment(expected.copy(), expected)
        for key in expected:
            changed = {**expected, key: "different"}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                runner.check_environment(changed, expected)

    def verify_fixture(self, *, exact=True, output=b'{"n":1}\n', replay=None):
        ref = self.root / "07_metadata/verification/results.json"
        ref.parent.mkdir(parents=True)
        ref.write_bytes(b'{"n":1}\n')
        info = {"release": "1.0.0", "release_integrity": "PASS", "document_changes": {}}

        def produce(root, folder):
            (folder / "results.json").write_bytes(output)
            return {"reference_exact": exact, "replay": replay or {"n": 1}}

        with patch.object(runner, "audit", return_value=info), patch.object(runner, "replay", produce):
            return runner.verify(self.root, self.out)

    def test_spades_success(self):
        report = self.verify_fixture()
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["reference_exact"])
        self.assertEqual(report, integrity.read(self.out / "verification.json"))

    def test_spades_requires_byte_equality(self):
        with self.assertRaisesRegex(ValueError, "byte-identical"):
            self.verify_fixture(output=b'{"n": 1}\n')
        self.assertEqual(integrity.read(self.out / "verification.json")["status"], "FAIL")

    def test_spades_requires_exact_receipt(self):
        with self.assertRaisesRegex(ValueError, "byte-identical"):
            self.verify_fixture(exact=False)

    def test_spades_requires_same_values(self):
        with self.assertRaisesRegex(ValueError, r"reference\.n"):
            self.verify_fixture(replay={"n": 2})

    def test_template_audit_requires_complete_replay(self):
        with self.assertRaisesRegex(ValueError, "Integrity-only"):
            runner.verify(self.root, self.out, integrity_only=True, examples=self.root)
        self.assertFalse(self.out.exists())
