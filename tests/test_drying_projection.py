"""Projection regressions: dropping a molecule must not alter surviving parameters."""
import unittest
import numpy as np
import openmm as mm
from openmm import unit
from drying_simulation.projection import project_system


def system_fixture():
    system = mm.System()
    for mass in [12, 16, 12, 16]:
        system.addParticle(mass)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(nb.NoCutoff)
    nb.setUseDispersionCorrection(False)
    nb.setName('parameterized nonbonded')
    nb.setForceGroup(3)
    for charge in [.2, -.2, .3, -.3]:
        nb.addParticle(charge, .31, .17)
    nb.addException(0, 1, -.01, .2, .03)
    nb.addException(2, 3, -.02, .25, .04)
    system.addForce(nb)
    bonds = mm.HarmonicBondForce()
    bonds.addBond(0, 1, .11, 500)
    bonds.addBond(2, 3, .12, 700)
    system.addForce(bonds)
    system.addConstraint(2, 3, .12)
    system.addForce(mm.CMMotionRemover(17))
    return system


class ProjectionTests(unittest.TestCase):
    def test_retained_parameters_and_constraints_are_remapped(self):
        source = system_fixture()
        child = project_system(source, [2, 3])
        self.assertEqual(child.getNumParticles(), 2)
        self.assertEqual(child.getConstraintParameters(0)[:2], [0, 1])
        nb = child.getForce(0)
        self.assertAlmostEqual(nb.getParticleParameters(0)[0].value_in_unit(unit.elementary_charge), .3)
        self.assertEqual(nb.getExceptionParameters(0)[:2], [0, 1])
        self.assertAlmostEqual(nb.getExceptionParameters(0)[2].value_in_unit(unit.elementary_charge**2), -.02)
        self.assertEqual(nb.getForceGroup(), 3)
        self.assertEqual(nb.getName(), 'parameterized nonbonded')
        self.assertEqual(child.getForce(2).getFrequency(), 17)
        self.assertEqual(source.getNumParticles(), 4)

    def test_identity_projection_preserves_energy_and_forces(self):
        source = system_fixture()
        child = project_system(source, [0, 1, 2, 3])
        states = []
        for system in [source, child]:
            integrator = mm.VerletIntegrator(.001)
            context = mm.Context(system, integrator, mm.Platform.getPlatformByName('Reference'))
            context.setPositions([[.1, .1, .1], [.21, .1, .1], [1, 1, 1], [1.12, 1, 1]])
            state = context.getState(getEnergy=True, getForces=True)
            states.append((state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)))
            del context, integrator
        self.assertAlmostEqual(states[0][0], states[1][0], places=12)
        np.testing.assert_allclose(states[0][1], states[1][1], rtol=0, atol=1e-12)

    def test_invalid_indices_and_partial_interactions_fail(self):
        for keep in [[-1], [4], [0, 0], [0.5], [True], [] , [2]]:
            with self.subTest(keep=keep), self.assertRaises(ValueError):
                project_system(system_fixture(), keep)

    def test_unsupported_force_and_virtual_site_fail_even_if_deleted(self):
        source = system_fixture()
        source.addForce(mm.CustomExternalForce('0'))
        with self.assertRaisesRegex(ValueError, 'Unsupported force'):
            project_system(source, [0, 1])
        source = system_fixture()
        source.setVirtualSite(3, mm.TwoParticleAverageSite(0, 1, .5, .5))
        with self.assertRaisesRegex(ValueError, 'Virtual'):
            project_system(source, [0, 1])

    def test_negative_constraint_endpoint_fails_before_openmm_context(self):
        source = system_fixture()
        source.addConstraint(-1, 1, .1)
        with self.assertRaisesRegex(ValueError, 'index'):
            project_system(source, [0, 1])


if __name__ == '__main__':
    unittest.main()
