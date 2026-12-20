import copy
import json
import tempfile
import unittest
from pathlib import Path

from workflow_config import load_sample, sample_identity, validate_sample, write_json


def example_config():
    return {
        "schema_version": 1, "sample_id": "material-A", "lineage_id": "material-A-wet-1",
        "box_nm": [5.0, 6.0, 7.0],
        "species": [{"name": "ABC", "role": "solute", "count": 2,
                     "template_pdb": "ABC.pdb", "template_xml": "ABC.xml",
                     "selections": {"contact": ["C1"], "axis": ["C1", "C2"]}}],
        "seeds": {"packing": 1, "velocities": 2, "thermostat": 3, "barostat": 4},
        "wet": {"temperature_K": 298.15, "pressure_bar": 1.0, "friction_per_ps": 1.0,
                "dt_ps": 0.002, "cutoff_nm": 1.0, "switch_nm": 0.9,
                "ewald_tolerance": 0.0005, "constraint_tolerance": 1e-6,
                "com_frequency": 100, "barostat_frequency": 25},
        "drying": {"temperature_K": 298.15, "friction_per_ps": 1.0, "dt_ps": 0.001,
                   "vapor_gap_nm": 4.0, "vacuum_box_multiplier_z": 4.0,
                   "collection_interval_ps": 5.0, "save_interval_ps": 50.0,
                   "stop_when_solvent_at_most": 0, "duration_ps": 5100.0},
        "analysis": {"contact_cutoff_nm": 0.45, "head_contact_cutoff_nm": 0.45,
                     "probe_nm": 0.14, "surface_points": 960, "max_lag_fraction": 0.5},
    }


class ConfigurationTests(unittest.TestCase):
    def test_valid_config_is_copied_and_labels_are_not_fixed(self):
        data = example_config()
        parsed = validate_sample(data, check_templates=False)
        parsed["species"][0]["count"] = 3
        self.assertEqual(data["species"][0]["count"], 2)

    def test_invalid_identity_composition_and_physics_fail(self):
        mutations = [
            lambda d: d.update(sample_id=""),
            lambda d: d.update(box_nm=[5, float("nan"), 5]),
            lambda d: d["species"][0].update(count=True),
            lambda d: d["species"][0].update(count=-1),
            lambda d: d["species"][0].update(role="unknown"),
            lambda d: d["species"].append(copy.deepcopy(d["species"][0])),
            lambda d: d["species"][0].update(count=0),
            lambda d: d["seeds"].update(thermostat=0),
            lambda d: d["wet"].update(switch_nm=1.1),
            lambda d: d["drying"].update(vacuum_box_multiplier_z=1.0),
            lambda d: d["analysis"].update(max_lag_fraction=1.1),
            lambda d: d["species"][0].update(template_xml="/machine/path.xml"),
        ]
        for mutate in mutations:
            data = example_config()
            mutate(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                validate_sample(data, check_templates=False)

    def test_identity_binds_content_and_survives_relocation(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            for folder in [first, second]:
                root = Path(folder)
                (root / "ABC.pdb").write_text("template structure\n")
                (root / "ABC.xml").write_text("template parameters\n")
                write_json(root / "sample.json", example_config())
            a = load_sample(Path(first) / "sample.json")
            b = load_sample(Path(second) / "sample.json")
            self.assertEqual(sample_identity(a), sample_identity(b))
            (Path(second) / "ABC.xml").write_text("different parameters\n")
            self.assertNotEqual(sample_identity(a), sample_identity(b))

    def test_atomic_json_failure_preserves_existing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.json"
            write_json(path, {"valid": 1})
            with self.assertRaises(ValueError):
                write_json(path, {"invalid": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"valid": 1})
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["data.json"])

    def test_missing_templates_fail_before_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                validate_sample(example_config(), base_dir=tmp)


if __name__ == "__main__":
    unittest.main()
