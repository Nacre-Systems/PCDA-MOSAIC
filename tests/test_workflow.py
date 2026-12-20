"""Exercise the four methods from a relocated copy without historical folders."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_relocated_four_stage_path_preserves_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "independent-methods"
            root.mkdir()
            for package in ("wet_simulation", "wet_analysis", "drying_simulation", "drying_analysis"):
                shutil.copytree(ROOT / package, root / package, ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(ROOT / "workflow_config.py", root)
            shutil.copytree(ROOT / "examples/synthetic", root / "example")
            environment = dict(os.environ, PYTHONPATH="")
            script = '''
from pathlib import Path
from workflow_config import load_sample
from wet_simulation.prepare import prepare
from wet_simulation.run import run
from drying_simulation.mobile import prepare_film, run_fresh
from wet_analysis.export import export_bundle
prepare('example/sample.json', 'example/packed.cif', 'wet-prepared')
run('wet-prepared', 'wet-run', steps=4, report_interval=1, platform='Reference')
wet_frames = sorted(Path('wet-run').glob('snapshots/*/coordinates.npz'))
assert len(wet_frames) == 5, wet_frames
wet_sample = load_sample('wet-run/sample.json')
export_bundle(wet_sample, 'wet-run/structure.cif', wet_frames, 'wet-analysis-input')
prepare_film('wet-run', 'film', lineage_id='synthetic-dry-1')
result = run_fresh('film', 'dry-run', platform='Reference')
assert result['solvent_remaining'] == 4
dry_sample = load_sample('film/sample.json')
dry_frames = sorted(Path('dry-run').glob('segment-*/coordinates.npz'))
assert len(dry_frames) == 3, dry_frames
export_bundle(dry_sample, 'film/structure.cif', dry_frames, 'dry-analysis-input',
              periodic_axes=(0, 1), radii_by_element={'C': .17})
'''
            result = subprocess.run([sys.executable, "-c", script], cwd=root, env=environment,
                                    capture_output=True, text=True, timeout=45)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for module, sample, inputs, output in [
                ("wet_analysis", "wet-run/sample.json", "wet-analysis-input", "wet.json"),
                ("drying_analysis", "film/sample.json", "dry-analysis-input", "dry.json"),
            ]:
                result = subprocess.run([sys.executable, "-m", module, "--sample", sample,
                                         "--coordinates", inputs + "/coordinates.npz", "--topology",
                                         inputs + "/topology.json", "--output", output],
                                        cwd=root, env=environment, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            wet = json.loads((root / "wet.json").read_text())
            dry = json.loads((root / "dry.json").read_text())
            self.assertEqual(len(wet["frames"]), 5)
            self.assertEqual(len(dry["frames"]), 3)
            self.assertEqual({row["molecule_count"] for row in wet["frames"] + dry["frames"]}, {3})
            self.assertEqual(dry["lineage_id"], "synthetic-dry-1")
            self.assertEqual(dry["memory_status"], "computed")
            self.assertEqual(dry["exposure_status"], "solute_only_occlusion")


if __name__ == "__main__":
    unittest.main()
