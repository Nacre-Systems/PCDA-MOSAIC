"""Static, synthetic regressions for the SPADES site-access analysis."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from functional_group_accessibility import geometry as g
from functional_group_accessibility import replay, verify


class SiteAccessTests(unittest.TestCase):
    def test_exact_area_is_unexposed(self):
        areas = np.array([0.1, np.nextafter(0.1, np.inf), 0.099])
        np.testing.assert_array_equal(g._exposed(areas), [False, True, False])

    def test_area_includes_all_four_atoms_and_uses_periodic_xy_only(self):
        # A group of well-separated spheres has the sum of the four full areas.
        xyz = np.array([[0.0, 0.0, z] for z in (0, 1, 2, 3, 4)])
        box = np.array([4.0, 4.0, 4.0])
        radii = np.array([0.17, 0.152, 0.152, 0.12]) + 0.14
        expected = (4 * np.pi * radii**2).sum()

        def area():
            return g._sasa(xyz, [6, 8, 8, 1, 6], [[0, 1, 2, 3]], box)[0]

        np.testing.assert_allclose(area(), [expected, expected], rtol=1e-14)
        # Move the other carbon over the hydroxyl H from across the x boundary.
        xyz[4] = [3.99, 0.0, 3.0]
        np.testing.assert_allclose(area(), expected - 4 * np.pi * radii[3] ** 2, rtol=1e-14)

    def test_donor_cutoff_and_same_repeat_exclusion(self):
        oh = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        h = np.array([[0.1, 0.0, 0.0], [0.1, 0.0, 0.0]])
        targets = np.array([[0.35, 0.0, 0.0], [np.nextafter(0.35, np.inf), 0.0, 0.0]])
        pairs = g._film_donors(oh, targets, h, np.full(3, 5.0))
        np.testing.assert_array_equal(pairs, [[False, True], [False, False]])

    def test_targeted_poses_keep_every_atom_and_first_donor_order(self):
        xyz = np.array([[0.01, 0.7, 0.4], [0.05, 0.1, 0.1], [0.05, 0.2, 0.1], [0.05, 0.1, 0.2]])
        order, poses, directions, keys = g._bank({"xyz_nm": xyz}, 1, [3, 2])
        np.testing.assert_array_equal(order, [1, 0, 2, 3])
        self.assertEqual(poses.shape, (2 * 33 * 8, 4, 3))
        self.assertEqual((keys[0], keys[264], keys[-1]), ((3, 0, 0), (2, 0, 0), (2, 32, 315)))
        np.testing.assert_allclose(poses[:, 0], 0.32 * directions, atol=1e-15)
        np.testing.assert_allclose(poses[:264, 3], 0.22 * directions[:264], atol=1e-15)
        # The bystander moves rigidly with the donor.
        np.testing.assert_allclose(
            np.linalg.norm(poses[:, 1] - poses[:, 0], axis=1), np.linalg.norm(xyz[0] - xyz[1])
        )

    def test_native_path_boundary_halfspace_and_bystander(self):
        with tempfile.TemporaryDirectory() as tmp:
            kernel = g._compile_kernel(Path(tmp))
            # A film atom high above the target lies on the path of atom 2.
            # Distance 0.25 nm exactly is permitted. The wrapped 0.125 nm is not.
            xyz = np.array([[0.0, 0.0, 9.0]])
            dirs = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
            poses = np.array([[[1.0, 0.0, 0.32], [x, 0.0, 0.0]] for x in [3.875, 0.4, 0.25, 0.3]])

            def run(floors):
                return g._sweep(
                    kernel,
                    xyz,
                    np.full(3, 4.0),
                    floors,
                    np.zeros((1, 3)),
                    np.array([[0.0, 0.0, 1.0]]),
                    dirs,
                    poses,
                )

            floors = np.full((2, 1), 0.25)
            self.assertEqual(tuple(a.item() for a in run(floors)), (2, 2))
            xyz[0, 2] = -1.0
            self.assertEqual(tuple(a.item() for a in run(floors)), (3, 0))
            with self.assertRaises(ValueError):
                run(np.full((2, 1), 0.50))
            with self.assertRaises(ValueError):
                run(np.full((1, 1), 0.25))

    def test_roundoff_does_not_excuse_classification_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved, out = Path(tmp) / "saved.csv", Path(tmp) / "obs.csv"
            saved.write_text("COOH_area_nm2,exposed\n0.1,0\n")
            with self.assertRaisesRegex(ValueError, "exposed"):
                replay.verify_table(
                    saved, out, [{"COOH_area_nm2": 0.1000000000000001, "exposed": 1}]
                )

    def test_bad_seal_and_unsafe_outputs_fail_before_compilation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "spades"
            src = root / "04_functional_group_accessibility" / "site_accessibility"
            src.mkdir(parents=True)
            (src / "evidence-seal.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "outside"):
                verify(root, root / "out")
            with self.assertRaisesRegex(ValueError, "fresh"):
                verify(root, Path(tmp))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify(root, Path(tmp) / "new")
            self.assertFalse((Path(tmp) / "new").exists())
