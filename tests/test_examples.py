import json
from pathlib import Path
import unittest

from workflow_config import load_sample, sample_identity


ROOT = Path(__file__).resolve().parents[1]


class ExampleTests(unittest.TestCase):
    def test_all_six_examples_are_valid_and_have_distinct_identities(self):
        paths = sorted((ROOT / "examples/pcda").glob("*.json"))
        paths = [p for p in paths if p.name != "historical-protocol.json"]
        paths.append(ROOT / "examples/synthetic/sample.json")
        self.assertEqual(len(paths), 6)
        samples = [load_sample(p) for p in paths]
        self.assertEqual(len({s["sample_id"] for s in samples}), 6)
        self.assertEqual(len({sample_identity(s) for s in samples}), 6)

    def test_mixture_uses_two_solvent_roles_with_no_extension_package(self):
        sample = load_sample(ROOT / "examples/pcda/chloroform-water.json")
        self.assertEqual(sum(s["role"] == "solvent" for s in sample["species"]), 2)

    def test_example_selections_refer_to_real_template_atoms(self):
        from openmm import app
        from workflow_config import template_path
        for path in (ROOT / "examples/pcda").glob("*.json"):
            if path.name == "historical-protocol.json":
                continue
            sample = load_sample(path)
            for species in sample["species"]:
                pdb = app.PDBFile(str(template_path(sample, species, "template_pdb")))
                names = {a.name for a in pdb.topology.atoms()}
                for selection in species["selections"].values():
                    self.assertTrue(set(selection) <= names)

    def test_real_templates_assemble_with_changed_counts_including_mixture(self):
        from wet_simulation.prepare import assemble
        for path in (ROOT / "examples/pcda").glob("*.json"):
            if path.name == "historical-protocol.json":
                continue
            sample = load_sample(path)
            for species in sample["species"]:
                species["count"] = 1
            with self.subTest(example=path.name):
                system, topology, molecules = assemble(sample)
                self.assertEqual(len(molecules), len(sample["species"]))
                self.assertEqual(system.getNumParticles(), topology.getNumAtoms())


if __name__ == "__main__":
    unittest.main()
