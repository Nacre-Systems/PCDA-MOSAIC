"""Offline checks for immutable input, scope reporting, and saved-frame math."""

import hashlib
import io
import struct
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analyte_encounters.statistics import verify_statistics
from reproducibility import __version__, histories, integrity, runner, trajectories
from reproducibility.paths import external_output


class ScopeTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name).resolve()
        self.root = self.base / "Dataset"
        self.root.mkdir()
        self.out = self.base / "output"

    def test_failed_or_inconsistent_integrity_cannot_pass(self):
        for status, changes in (("FAIL", {}), ("PASS", {"README.md": {}})):
            info = {"release": "1.0.0", "release_integrity": status, "document_changes": changes}
            out = self.base / status
            with self.subTest(status=status), patch.object(runner, "audit", return_value=info):
                with self.assertRaisesRegex(ValueError, "integrity"):
                    runner.verify(self.root, out, integrity_only=True)
                self.assertEqual(integrity.read(out / "verification.json")["status"], "FAIL")

    def test_integrity_does_not_start_replay(self):
        with (
            patch.object(runner, "audit", return_value={
                "release": "1.0.0", "release_integrity": "PASS", "document_changes": {}
            }),
            patch.object(runner, "replay") as replay,
        ):
            report = runner.verify(self.root, self.out, integrity_only=True)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["mode"], "integrity")
            self.assertEqual(report["pcda_mosaic"], __version__)
            replay.assert_not_called()
            with self.assertRaises(FileExistsError):
                runner.verify(self.root, self.out)

    def test_scientific_failure_keeps_receipt(self):
        with (
            patch.object(runner, "audit", return_value={
                "release": "1.0.0", "release_integrity": "PASS", "document_changes": {}
            }),
            patch.object(runner, "replay", side_effect=ValueError("Pair disagreement")),
        ):
            with self.assertRaisesRegex(ValueError, "Pair disagreement"):
                runner.verify(self.root, self.out)
            receipt = integrity.read(self.out / "verification.json")
            self.assertEqual(receipt["status"], "FAIL")
            self.assertIn("Pair disagreement", receipt["error"])

    def test_every_payload_requires_exact_size_and_digest(self):
        expected = {"bytes": 6, "sha256": hashlib.sha256(b"sealed").hexdigest()}
        for name in ("README.md", "RIGHTS.md", "DATA-DICTIONARY.md", "data.csv"):
            path = self.root / name
            with self.subTest(name=name):
                path.write_bytes(b"sealed")
                self.assertEqual(integrity.inspect_files({name: path}, {name: expected}), 6)
                for content in (b"edited", b"longer text"):
                    path.write_bytes(content)
                    with self.assertRaisesRegex(ValueError, "file change"):
                        integrity.inspect_files({name: path}, {name: expected})
                with self.assertRaisesRegex(ValueError, "inventory"):
                    integrity.inspect_files({}, {name: expected})

    def test_input_aliases_and_traversal(self):
        alias = self.base / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        for path in [self.root, self.root / "new", alias / "new", self.root / "sub" / ".." / "new"]:
            with self.assertRaises(ValueError):
                runner.verify(self.root, path)
        self.assertFalse((self.root / "new").exists())
        with self.assertRaises(ValueError):
            verify_statistics(self.root, self.base, self.root / "new")
        with self.assertRaises(ValueError):
            external_output(self.root / "new", self.root)
        if (self.base / "dataset").exists():
            with self.assertRaises(ValueError):
                external_output(self.base / "dataset" / "new", self.root)
        for name in ["..", "a/../../b", "/root", "x\\y", "", "a//file", "./data"]:
            with self.assertRaises(ValueError):
                integrity.safe_name(name)

    def test_manifest_pin_and_links(self):
        path = self.root / integrity.MANIFEST
        path.parent.mkdir(parents=True)
        path.write_text("counterfeit")
        (self.root / integrity.SEAL).write_text(
            integrity.sha(path) + "  " + integrity.MANIFEST + "\n"
        )
        with self.assertRaisesRegex(ValueError, "manifest or seal"):
            integrity.audit(self.root)
        (self.root / "alias").symlink_to(path)
        with self.assertRaisesRegex(ValueError, "link"):
            integrity.inventory(self.root)

    def test_indexed_sources_and_version(self):
        project = Path(__file__).resolve().parents[1]
        with (project / "pyproject.toml").open("rb") as f:
            metadata = tomllib.load(f)["project"]
        self.assertEqual(metadata["version"], __version__)
        self.assertEqual(metadata["name"], "pcda-mosaic")
        self.assertEqual(set(metadata["optional-dependencies"]), {"spades"})
        self.assertEqual(metadata["scripts"]["pcda-mosaic-verify"], "reproducibility.runner:main")
        inventory = integrity.rows(project / "docs/spades-implementations.csv")
        self.assertEqual(len(inventory), 29)
        self.assertEqual(len({r["spades_path"] for r in inventory}), 29)
        for rec in inventory:
            self.assertRegex(rec["source_sha256"], r"^[a-f0-9]{64}$")
            if rec["implementation_path"]:
                self.assertTrue((project / rec["implementation_path"]).is_file())
            if rec["disposition"] == "kernel":
                self.assertEqual(
                    integrity.sha(project / rec["implementation_path"]), rec["source_sha256"]
                )


class SavedFrames(unittest.TestCase):
    def test_xy_periodicity_open_z_and_strict_boundary(self):
        box = np.diag([10.0, 10.0, 10.0])
        xyz = np.zeros((3, 3, 3))
        xyz[1, :, :] = [0.45, 0.0, 0.0]
        xyz[2, :, :] = [0.0, 0.0, 9.99]
        self.assertFalse(histories.head_pairs(xyz, box).any())
        xyz[1, 2, 0] = 9.96
        self.assertEqual(histories.head_pairs(xyz, box).tolist(), [True, False, False])
        xyz[1, 2, 0] = np.nextafter(0.45, 0.0)
        self.assertTrue(histories.head_pairs(xyz, box)[0])
        xyz[1, 2, 0] = np.nan
        with self.assertRaises(ValueError):
            histories.head_pairs(xyz, box)

    def test_dcd_delimiters_and_truncation(self):
        prefix = struct.pack("<i", 4)
        self.assertEqual(trajectories.record(io.BytesIO(prefix + b"CORD" + prefix), 4), b"CORD")
        for data in [prefix + b"COR", prefix + b"CORD" + struct.pack("<i", 3), prefix + b"CORD"]:
            with self.assertRaises(ValueError):
                trajectories.record(io.BytesIO(data), 4)
