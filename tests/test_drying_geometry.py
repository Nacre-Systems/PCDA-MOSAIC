"""Whole molecule unwrapping, vapor selection and neutral slab guards."""
import unittest
import numpy as np
import openmm as mm
from openmm import unit
from drying_simulation.mobile import open_film, local_map, vapor_molecules, make_system
from tests.test_drying_projection import system_fixture


class GeometryTests(unittest.TestCase):
    def test_boundary_split_molecules_remain_whole_and_lateral_area_fixed(self):
        x = np.array([[1, 1, 3.95], [1, 1, .05], [2, 2, 2], [2, 2, 2.12]])
        y, box = open_film(x, [4, 4, 4], {7: np.array([0, 1]), 19: np.array([2, 3])}, [(0, 1), (2, 3)], 4)
        np.testing.assert_allclose(box, [4, 4, 16])
        self.assertAlmostEqual(np.linalg.norm(y[0] - y[1]), .1)
        np.testing.assert_allclose(y[:, :2], x[:, :2])
        np.testing.assert_array_equal(x[:, 2], [3.95, .05, 2, 2.12])

    def test_disconnected_partial_and_cross_molecule_bonds_are_rejected(self):
        for molecules, bonds in [({7: [0, 1]}, []), ({7: [0]}, []), ({7: [0], 19: [1]}, [(0, 1)])]:
            with self.subTest(molecules=molecules), self.assertRaises(ValueError):
                open_film([[0, 0, 0], [0, 0, .1]], [4, 4, 4], molecules, bonds, 4)
        with self.assertRaisesRegex(ValueError, 'orthorhombic'):
            open_film([[0, 0, 0]], [[4, 0, 0], [1, 4, 0], [0, 0, 4]], {7: [0]}, [], 4)

    def test_collection_requires_all_atoms_and_configured_removable_identity(self):
        x = np.zeros((6, 3))
        x[:, 2] = [12, 12.1, 10.9, 11.1, 4, 4.1]
        molecules = {7: [0, 1], 19: [2, 3], 32: [4, 5]}
        self.assertEqual(vapor_molecules(x, molecules, {19, 32}, 8, 3), [32])
        self.assertEqual(vapor_molecules(x, molecules, {7, 19, 32}, 8, 3), [7, 32])

    def test_atom_map_keeps_original_molecule_ids_after_deletion(self):
        self.assertEqual(local_map({7: [0, 1], 19: [2, 3], 32: [4, 5]}, [0, 1, 4, 5]), {7: [0, 1], 32: [2, 3]})
        with self.assertRaisesRegex(ValueError, 'Partial'):
            local_map({7: [0, 1], 19: [2, 3]}, [0, 1, 3])
        with self.assertRaises(ValueError):
            local_map({7: [0, 1]}, [-1])

    def test_slab_rebuild_preserves_charges_and_disables_bulk_tail_correction(self):
        source = system_fixture()
        source.getForce(0).setNonbondedMethod(mm.NonbondedForce.PME)
        source.getForce(0).setUseDispersionCorrection(True)
        child = make_system(source, [2, 3], [4, 4, 16])
        self.assertFalse(child.getForce(0).getUseDispersionCorrection())
        self.assertTrue(source.getForce(0).getUseDispersionCorrection())
        self.assertEqual(child.getNumForces(), 4)
        self.assertAlmostEqual(child.getForce(0).getParticleParameters(0)[0].value_in_unit(unit.elementary_charge), .3)
        self.assertIsInstance(child.getForce(3), mm.CustomCVForce)
        source.getForce(0).setParticleParameters(3, -.2, .31, .17)
        with self.assertRaisesRegex(ValueError, 'neutral'):
            make_system(source, [2, 3], [4, 4, 16])


if __name__ == '__main__':
    unittest.main()
