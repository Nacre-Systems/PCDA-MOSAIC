"""Local parity audit reads preserved source definitions, never runs a campaign."""
import ast
import copy
import json
import math
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / "_sources/002/pilot.py").is_file(), "Local legacy comparison needs preserved source snapshots")
class LegacyScheduleTests(unittest.TestCase):
    def test_template_assembly_matches_original_for_all_reference_compositions(self):
        import openmm as mm
        from openmm import app
        from workflow_config import load_sample
        from wet_simulation.prepare import assemble
        source = ROOT / '_sources/002/pilot.py'
        function = next(n for n in ast.parse(source.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'assemble')
        templates = ROOT / 'examples/pcda'
        registry = {p.stem: app.PDBFile(str(p)).topology.getNumAtoms()
                    for p in (templates/'templates').glob('*.pdb')}
        namespace = {'ROOT': templates, 'ATOM_COUNTS': registry, 'ET': ET, 'copy': copy, 'math': math}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
        for name in ('ethanol', 'acetone', 'chloroform', 'thf', 'chloroform-water'):
            sample = load_sample(templates / (name+'.json'))
            sample['box_nm'] = [6., 6., 6.]
            for species in sample['species']:
                species['count'] = 1
            counts = {s['name']: s['count'] for s in sample['species']}
            counts.setdefault('HOH', 0)
            original, _ = namespace['assemble'](counts, 6.)
            current, _, _ = assemble(sample)
            with self.subTest(sample=name):
                self.assertEqual(mm.XmlSerializer.serialize(current), mm.XmlSerializer.serialize(original))

    def test_executable_pilot_preset_matches_original_stage_definition(self):
        tree = ast.parse((ROOT / "_sources/002/pilot.py").read_text())
        run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run")
        assignment = next(node for node in run.body if isinstance(node, ast.Assign)
                          and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "stages")
        legacy = ast.literal_eval(assignment.value)
        preset = json.loads((ROOT / "examples/pcda/protocols/pilot.json").read_text())
        current = [(s["name"], s["duration_ps"], s["dt_ps"], s["restraint_k"], s["barostat_frequency"])
                   for s in preset["stages"]]
        self.assertEqual(current, legacy)
        self.assertEqual(sum(s[1] for s in current), 200)
        self.assertEqual(preset["minimization"], {"tolerance_kj_mol_nm": 10., "max_iterations": 10000})
        self.assertEqual(preset["screen"]["temperature_tolerance_K"], 2.)
        self.assertEqual(preset["screen"]["density_relative_tolerance"], .01)

    def test_executable_equilibration_matches_both_original_versions(self):
        preset = json.loads((ROOT / "examples/pcda/protocols/equilibration.json").read_text())
        current = [(s["name"], round(s["duration_ps"] / s["dt_ps"]), s["restraint_k"], s["barostat_frequency"])
                   for s in preset["stages"]]
        for source_id in (3, 4):
            path = ROOT / f"_sources/{source_id:03}/equilibrate.py"
            tree = ast.parse(path.read_text())
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "schedule")
            namespace = {}
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
            with self.subTest(source=source_id):
                self.assertEqual(current, namespace["schedule"](False))
        self.assertEqual(sum(s["duration_ps"] for s in preset["stages"][:-1]), 6000)
        self.assertEqual(preset["stages"][-1]["duration_ps"], 300000)
        self.assertEqual(preset["parent_admission"], {"duration_ps": 200., "require_pilot_screen": True})

    def test_reference_drying_initialization_matches_original_packet(self):
        for source_id, name in [(82, "ethanol"), (85, "acetone"), (88, "chloroform"), (91, "thf")]:
            historical = json.loads((ROOT / f"_sources/{source_id:03}/protocol.json").read_text())
            current = json.loads((ROOT / f"examples/pcda/{name}.json").read_text())["drying"]
            with self.subTest(sample=name):
                for key in ("temperature_K", "friction_per_ps", "dt_ps", "vapor_gap_nm", "vacuum_box_multiplier_z",
                            "collection_interval_ps", "save_interval_ps"):
                    self.assertEqual(current[key], historical[key])
                self.assertEqual(current["duration_ps"], historical["pilot_ps"] + historical["drying_ps"])
                self.assertEqual(current["initialization"]["pilot_duration_ps"], historical["pilot_ps"])
                self.assertEqual(current["initialization"]["pilot_temperature_bounds_K"], historical["pilot_temperature_bounds_K"])
                self.assertEqual(current["initialization"]["velocity_mode"], "thermal")


if __name__ == "__main__":
    unittest.main()
