"""Small neutral molecules exercise identity and parameter copying, not chemistry."""
import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import openmm as mm
from openmm import app, unit


def make_inputs(folder):
    """Two arbitrary residue labels, with different counts and no campaign names."""
    folder = Path(folder)
    sample = {
        "schema_version": 1, "sample_id": "replica-two", "lineage_id": "lineage-two",
        "box_nm": [4., 4., 4.],
        "species": [], "seeds": {"packing": 11, "velocities": 12, "thermostat": 13, "barostat": 14},
        "wet": {"temperature_K": 100., "pressure_bar": 1., "friction_per_ps": 1.,
                "dt_ps": .001, "cutoff_nm": 1., "switch_nm": .9,
                "ewald_tolerance": .0005, "constraint_tolerance": 1e-6,
                "com_frequency": 100, "barostat_frequency": 25},
        "drying": {"temperature_K": 100., "friction_per_ps": 1., "dt_ps": .001,
                   "vapor_gap_nm": 2., "vacuum_box_multiplier_z": 4.,
                   "collection_interval_ps": 1., "save_interval_ps": 1.,
                   "stop_when_solvent_at_most": 0, "duration_ps": 1.},
        "analysis": {"contact_cutoff_nm": .45, "head_contact_cutoff_nm": .45,
                     "probe_nm": .14, "surface_points": 24, "max_lag_fraction": .5},
    }
    packed_top = app.Topology()
    packed_chain = packed_top.addChain()
    packed_positions = []
    local = np.array([[0., 0., 0.], [.15, 0., 0.], [.23, .13, 0.], [.38, .14, .09]])
    molecule_number = 0
    for name, role, count in (("AXQ", "solute", 2), ("BZR", "solvent", 3)):
        top = app.Topology()
        residue = top.addResidue(name, top.addChain())
        atoms = [top.addAtom(f"C{i + 1}", app.element.carbon, residue) for i in range(4)]
        for i in range(3):
            top.addBond(atoms[i], atoms[i + 1])
        with (folder / f"{name}.pdb").open("w") as handle:
            app.PDBFile.writeFile(top, local * unit.nanometer, handle)
        system = mm.System()
        for _ in atoms:
            system.addParticle(12.3)
        system.addConstraint(0, 1, .15)
        bonds = mm.HarmonicBondForce()
        bonds.addBond(1, 2, float(np.linalg.norm(local[2] - local[1])), 300.)
        bonds.addBond(2, 3, float(np.linalg.norm(local[3] - local[2])), 400.)
        angles = mm.HarmonicAngleForce()
        angles.addAngle(0, 1, 2, 2., 17.)
        torsions = mm.PeriodicTorsionForce()
        torsions.addTorsion(0, 1, 2, 3, 2, .3, 1.7)
        nb = mm.NonbondedForce()
        for _ in atoms:
            nb.addParticle(0., .25, .1)
        for a in range(4):
            for b in range(a + 1, 4):
                nb.addException(a, b, 0., .25, 0.)
        for force in (bonds, angles, torsions, nb):
            system.addForce(force)
        (folder / f"{name}.xml").write_text(mm.XmlSerializer.serialize(system))
        sample["species"].append({"name": name, "role": role, "count": count,
                                  "template_pdb": f"{name}.pdb", "template_xml": f"{name}.xml",
                                  "selections": {"head": ["C1"], "axis": ["C1", "C4"]}})
        for _ in range(count):
            new_residue = packed_top.addResidue(name, packed_chain)
            new_atoms = [packed_top.addAtom(a.name, a.element, new_residue) for a in atoms]
            for i in range(3):
                packed_top.addBond(new_atoms[i], new_atoms[i + 1])
            translation = np.array([.5 + (molecule_number % 3), .5 + molecule_number // 3, .5])
            packed_positions.extend(local + translation)
            molecule_number += 1
    packed_top.setPeriodicBoxVectors(np.diag(sample["box_nm"]) * unit.nanometer)
    with (folder / "packed.cif").open("w") as handle:
        app.PDBxFile.writeFile(packed_top, np.array(packed_positions) * unit.nanometer, handle)
    (folder / "sample.json").write_text(json.dumps(sample))
    return sample


class WetPreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sample = make_inputs(self.root)
        self.prepare_module = importlib.import_module("wet_simulation.prepare")

    def prepare(self, name="prepared"):
        return self.prepare_module.prepare(self.root / "sample.json", self.root / "packed.cif", self.root / name)

    def test_count_order_constraints_and_force_parameters_are_preserved(self):
        self.prepare()
        sample, system, top, xyz, manifest = self.prepare_module.load_prepared(self.root / "prepared")
        self.assertEqual(system.getNumParticles(), 20)
        self.assertEqual(top.getNumBonds(), 15)
        self.assertEqual([r.name for r in top.residues()], ["AXQ", "AXQ", "BZR", "BZR", "BZR"])
        self.assertEqual(system.getNumConstraints(), 5)
        self.assertEqual(tuple(system.getConstraintParameters(4)[:2]), (16, 17))
        self.assertEqual(xyz.shape, (20, 3))
        self.assertEqual(manifest["molecule_ids"], [0, 1, 2, 3, 4])
        self.assertEqual(manifest["molecules"][-1], {
            "molecule_id": 4, "species": "BZR", "role": "solvent", "atom_start": 16, "atom_count": 4})
        forces = {type(f).__name__: f for f in system.getForces()}
        self.assertEqual(forces["HarmonicBondForce"].getNumBonds(), 10)
        self.assertEqual(forces["HarmonicAngleForce"].getNumAngles(), 5)
        self.assertEqual(forces["PeriodicTorsionForce"].getNumTorsions(), 5)
        self.assertAlmostEqual(forces["PeriodicTorsionForce"].getTorsionParameters(4)[-1].value_in_unit(unit.kilojoule_per_mole), 1.7)
        self.assertEqual(forces["NonbondedForce"].getNumExceptions(), 30)
        self.assertEqual(forces["NonbondedForce"].getNonbondedMethod(), mm.NonbondedForce.PME)
        self.assertAlmostEqual(system.getParticleMass(19).value_in_unit(unit.dalton), 12.3)
        self.assertEqual(sample["sample_id"], "replica-two")

    def test_existing_output_and_corrupt_artifacts_are_rejected(self):
        self.prepare()
        with self.assertRaises(FileExistsError):
            self.prepare()
        (self.root / "prepared" / "positions.npy").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash"):
            self.prepare_module.load_prepared(self.root / "prepared")

    def test_prepared_folder_is_self_contained(self):
        self.prepare()
        (self.root / "AXQ.xml").unlink()
        (self.root / "AXQ.pdb").unlink()
        sample, *_ = self.prepare_module.load_prepared(self.root / "prepared")
        self.assertTrue((self.root / "prepared" / sample["species"][0]["template_xml"]).is_file())

    def test_multiple_template_residues_and_unsupported_force_fail(self):
        path = self.root / "AXQ.xml"
        system = mm.XmlSerializer.deserialize(path.read_text())
        system.addForce(mm.CustomExternalForce("x*x"))
        path.write_text(mm.XmlSerializer.serialize(system))
        with self.assertRaisesRegex(ValueError, "unsupported force"):
            self.prepare()
        self.assertFalse((self.root / "prepared").exists())
        make_inputs(self.root)
        pdb = (self.root / "AXQ.pdb").read_text()
        lines = pdb.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("HETATM") and line[12:16].strip() == "C4":
                lines[i] = line[:22] + "   2" + line[26:]
        (self.root / "AXQ.pdb").write_text("\n".join(lines) + "\n")
        with self.assertRaisesRegex(ValueError, "one.*residue"):
            self.prepare()

    def test_offsets_virtual_sites_and_incompatible_force_settings_fail(self):
        path = self.root / "BZR.xml"
        for mutate, message in (
            (lambda s: s.setVirtualSite(3, mm.TwoParticleAverageSite(0, 1, .5, .5)), "virtual"),
            (lambda s: next(f for f in s.getForces() if isinstance(f, mm.NonbondedForce)).addGlobalParameter("lambda", 0.), "offset|global"),
            (lambda s: s.getForce(0).setUsesPeriodicBoundaryConditions(True), "incompatible"),
        ):
            make_inputs(self.root)
            system = mm.XmlSerializer.deserialize(path.read_text())
            mutate(system)
            path.write_text(mm.XmlSerializer.serialize(system))
            with self.assertRaisesRegex(ValueError, message):
                self.prepare()

    def test_packed_molecule_identity_geometry_and_periodic_clashes_fail(self):
        path = self.root / "packed.cif"
        original = path.read_text()
        path.write_text(original.replace("AXQ", "BAD"))
        with self.assertRaisesRegex(ValueError, "identity|order"):
            self.prepare()
        path.write_text(original)
        pdb = app.PDBxFile(str(path))
        xyz = np.array(pdb.positions.value_in_unit(unit.nanometer))
        xyz[1, 1] += .1
        with path.open("w") as handle:
            app.PDBxFile.writeFile(pdb.topology, xyz * unit.nanometer, handle)
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.prepare()
        xyz = np.array(pdb.positions.value_in_unit(unit.nanometer))
        xyz[4:8] = xyz[:4] + [4., 0., 0.]
        with path.open("w") as handle:
            app.PDBxFile.writeFile(pdb.topology, xyz * unit.nanometer, handle)
        with self.assertRaisesRegex(ValueError, "clash"):
            self.prepare()

    def test_wrong_packed_box_and_invalid_parameters_fail_before_output(self):
        path = self.root / "packed.cif"
        pdb = app.PDBxFile(str(path))
        pdb.topology.setPeriodicBoxVectors(np.diag([5., 4., 4.]) * unit.nanometer)
        with path.open("w") as handle:
            app.PDBxFile.writeFile(pdb.topology, pdb.positions, handle)
        with self.assertRaisesRegex(ValueError, "box"):
            self.prepare()
        for mutate, message in (
            (lambda s: s.setConstraintParameters(0, 0, 1, -.15), "constraint"),
            (lambda s: next(f for f in s.getForces() if isinstance(f, mm.NonbondedForce)).setParticleParameters(0, 0., .25, -.1), "nonbonded"),
            (lambda s: next(f for f in s.getForces() if isinstance(f, mm.NonbondedForce)).setParticleParameters(0, 1., .25, .1), "non-neutral"),
        ):
            make_inputs(self.root)
            system = mm.XmlSerializer.deserialize((self.root / "AXQ.xml").read_text())
            mutate(system)
            (self.root / "AXQ.xml").write_text(mm.XmlSerializer.serialize(system))
            with self.assertRaisesRegex(ValueError, message):
                self.prepare()
            self.assertFalse((self.root / "prepared").exists())


class WetRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        make_inputs(self.root)
        self.prepare_module = importlib.import_module("wet_simulation.prepare")
        self.run_module = importlib.import_module("wet_simulation.run")
        self.prepare_module.prepare(self.root / "sample.json", self.root / "packed.cif", self.root / "prepared")

    def test_explicit_two_step_reference_run_records_bounded_final_state(self):
        result = self.run_module.run(self.root / "prepared", self.root / "run", steps=2,
                                     platform="Reference", report_interval=1)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["steps_completed"], 2)
        self.assertAlmostEqual(result["time_ps"], .002)
        self.assertEqual(result["sample_id"], "replica-two")
        self.assertEqual(result["lineage_id"], "lineage-two")
        self.assertEqual(result["identity"]["engine_version"], mm.__version__)
        self.assertTrue((self.root / "run" / "checkpoint.chk").is_file())
        self.assertTrue((self.root / "run" / "state.xml").is_file())
        positions = np.load(self.root / "run" / "positions.npy", allow_pickle=False)
        self.assertTrue(np.isfinite(positions).all())
        endpoint_sample, _, top, endpoint_positions, manifest = self.prepare_module.load_prepared(self.root / "run")
        self.assertEqual(manifest["stage"], "wet_endpoint")
        self.assertEqual(top.getNumBonds(), 15)
        np.testing.assert_array_equal(positions, endpoint_positions)
        self.assertEqual(endpoint_sample["sample_id"], "replica-two")
        frames = sorted((self.root / "run" / "snapshots").glob("*/coordinates.npz"))
        self.assertEqual(len(frames), 3)
        with np.load(frames[-1], allow_pickle=False) as frame:
            np.testing.assert_array_equal(frame["positions_nm"], positions)
            np.testing.assert_array_equal(frame["source_atom_indices"], np.arange(20))
            self.assertAlmostEqual(float(frame["time_ps"]), .002)
        frame_meta = json.loads(frames[-1].with_name("metadata.json").read_text())
        self.assertEqual(frame_meta["lineage_id"], "lineage-two")
        with self.assertRaisesRegex(ValueError, "continuation"):
            self.run_module.run(self.root / "run", self.root / "no-implicit-restart", steps=2, platform="Reference")
        with self.assertRaises(FileExistsError):
            self.run_module.run(self.root / "prepared", self.root / "run", steps=2, platform="Reference")

    def test_invalid_duration_or_platform_is_rejected_before_output(self):
        for steps in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                self.run_module.run(self.root / "prepared", self.root / "bad", steps=steps, platform="Reference")
        with self.assertRaises(ValueError):
            self.run_module.run(self.root / "prepared", self.root / "bad", steps=2, platform="NotAPlatform")
        self.assertFalse((self.root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
