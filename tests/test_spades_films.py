"""Synthetic regression tests for saved PCDA film reconstruction. No simulation engine."""

import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from virtual_polymerization import (
    Tetramer,
    directed_quartets,
    e_deviations,
    placed_coordinates,
    reconstruct,
    rigid_fit,
    verify,
)
from virtual_polymerization.model import _exceptions
from virtual_polymerization.replay import _positions


class QuartetTests(unittest.TestCase):
    def test_directed_neighbours_lateral_images_and_ties(self):
        # Cross the x boundary twice, keeping the accumulated image. ID 1 would
        # look closest to 0 if z were wrapped with the same 10 nm period.
        c13 = [[9, 0, 0], [0, 0, 0], [9, 0, 1], [0, 0, 2]]
        c16 = [[0, 0, 0], [9, 0, 10], [0, 0, 0], [0, 0, 1]]
        ids, images = directed_quartets(c13, c16, [10, 10])
        self.assertEqual(ids.tolist(), [[0, 2, 3, 1]])
        self.assertEqual(images.tolist(), [[[0, 0], [1, 0], [2, 0], [1, 0]]])
        ties = np.zeros((8, 3))
        ids, _ = directed_quartets(ties, ties, [10, 10])
        self.assertEqual(ids.tolist(), [[0, 1, 2, 3], [4, 5, 6, 7]])

    def test_incomplete_or_invalid_coordinates(self):
        xyz = np.zeros((4, 3))
        with self.assertRaises(ValueError):
            directed_quartets(xyz[:3], xyz[:3], [1, 1])
        with self.assertRaises(ValueError):
            directed_quartets(xyz, xyz, [1, 0])
        with self.assertRaises(ValueError):
            directed_quartets(xyz, np.full_like(xyz, np.nan), [1, 1])

    def test_rigid_fit_ignores_missing_cap_target_and_forbids_reflection(self):
        x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [3, 2, 1]], float)
        h = [True, True, True, True, False]
        target = x @ [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] + [4, 5, 6]
        parent = target.copy()
        parent[4] = np.nan
        np.testing.assert_allclose(rigid_fit(x, parent, h), target, atol=1e-13)
        reflected = x * [-1, 1, 1]
        recovered = rigid_fit(x, reflected, h)
        self.assertGreater(np.linalg.det(recovered[1:4] - recovered[0]), 0)
        self.assertFalse(np.allclose(recovered, reflected))

    def test_translation_order_and_limit(self):
        # Applying the two shifts together would lose the tiny second shift.
        x = np.array([[[1.0, 0.0, 0.0]]])
        shift = np.array([[-1.0, 0.0, 0.0]])
        tail = np.array([[1e-20, 0.0, 0.0]])
        np.testing.assert_array_equal(placed_coordinates(x, shift, tail)[0], tail)
        placed_coordinates(x, 2 * shift, tail)
        with self.assertRaisesRegex(ValueError, "2 nm"):
            placed_coordinates(x, np.nextafter(2.0, np.inf) * shift, tail)
        with self.assertRaises(ValueError):
            placed_coordinates(x, shift[0], tail)


class PlacementTests(unittest.TestCase):
    def setUp(self):
        # Synthetic E dihedrals, with each quartet parallel to the xy plane.
        one = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, -1, 0]], float)
        self.xyz = np.concatenate([one + [0, 0, z] for z in range(3)])
        self.maps = [shift + i for shift in (100, 200, 300) for i in (26, 23, 125, 127)]
        self.template = Tetramer(
            {"site_maps": self.maps, "site_elements": ["C"] * 12},
            [],
            self.xyz,
            np.array([[0, 1], [1, 2], [2, 3]]),
        )
        self.fit = {
            "fitted_nm": self.xyz[None].copy(),
            "native_placement_translation_nm": np.zeros((1, 3)),
            "native_to_dry_translation_nm": np.zeros((1, 3)),
        }
        self.frame = {
            "positions_nm": self.xyz[None].copy(),
            "placement_translations_native_nm": np.zeros((1, 3)),
            "cell_lengths_nm": np.array([10.0, 10.0, 10.0]),
            "slab_walls_nm": np.array([-1.0, 3.0]),
        }
        self.spec = {
            "as_placed_coordinates_f64le_sha256": sha256(
                self.xyz.astype("<f8").tobytes()
            ).hexdigest(),
            "cell_lengths_nm": [10.0, 10.0, 10.0],
            "slab_walls_nm": [-1.0, 3.0],
        }

    def test_map_order_and_cis_deviation(self):
        flipped = self.xyz.copy()
        flipped[7, 1] = 1.0
        np.testing.assert_allclose(
            e_deviations(flipped[None, ::-1], self.maps[::-1]), [[0.0, 180.0, 0.0]]
        )
        flipped[7, 1] = 0.0
        with self.assertRaisesRegex(ValueError, "Undefined E"):
            e_deviations(flipped[None], self.maps)

    def test_explicit_exclusions_and_one_four_coverage(self):
        bonds = [(0, 1), (1, 2), (2, 3)]
        zero = (("eps", "0"), ("q", "0"))
        scaled = (("eps", "0.125"), ("q", "-0.01"))
        terms = {(pair, zero): 1 for pair in bonds + [(0, 2), (1, 3)]}
        counts = {"1": 6, "2": 4, "3": 2}
        with self.assertRaisesRegex(ValueError, "missing exceptions"):
            _exceptions(bonds, terms, 2, counts)
        terms[(0, 3), scaled] = 1
        _exceptions(bonds, terms, 2, counts)
        terms[(0, 2), scaled] = terms.pop(((0, 2), zero))
        with self.assertRaisesRegex(ValueError, "nonzero excluded"):
            _exceptions(bonds, terms, 2, counts)

    def test_altered_fit_and_altered_placement(self):
        args = self.template, self.fit, self.frame, self.xyz[None], self.spec
        restored, error, deviations = _positions(*args)
        np.testing.assert_array_equal(restored, self.frame["positions_nm"])
        self.assertEqual(error, 0.0)
        self.assertEqual(deviations.max(), 0.0)
        self.fit["fitted_nm"][0, 0, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "rigid fits"):
            _positions(*args)
        self.fit["fitted_nm"][0, 0, 0] = 0.0
        self.spec["as_placed_coordinates_f64le_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "placement coordinates"):
            _positions(*args)

    def test_output_must_be_new_and_external(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "data"
            root.mkdir()
            with self.assertRaisesRegex(ValueError, "external output"):
                verify(root, root / "out")
            with self.assertRaises(FileExistsError):
                verify(root, base)
            with self.assertRaisesRegex(ValueError, "Unknown solvent"):
                reconstruct(root, "../solvent")
            self.assertEqual(list(root.iterdir()), [])
