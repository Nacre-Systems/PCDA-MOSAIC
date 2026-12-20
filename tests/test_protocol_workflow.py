"""A relocated publication copy executes both staged phases and restart modes."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class FullProtocolWorkflowTests(unittest.TestCase):
    def test_relocated_staged_resume_native_extension_portable_branch_and_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for package in ('wet_simulation', 'wet_analysis', 'drying_simulation', 'drying_analysis'):
                shutil.copytree(ROOT/package, root/package, ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copy(ROOT/'workflow_config.py', root)
            shutil.copytree(ROOT/'examples/synthetic', root/'example')
            script = '''
from pathlib import Path
import json
from workflow_config import load_sample
from wet_simulation.prepare import prepare
from wet_simulation.protocol import run_protocol
from drying_simulation.mobile import prepare_film, run_fresh, run_resume, continue_run, migrate_run
from wet_analysis.export import export_bundle
from wet_analysis.core import load_bundle, frame_metrics
prepare('example/sample.json', 'example/packed.cif', 'prepared')
for phase, parent in [('pilot', 'prepared'), ('equilibration', 'pilot')]:
    protocol = Path('example/protocols')/(phase+'.json')
    stopped = run_protocol(parent, phase, protocol, platform='Reference', stop_after_steps=2)
    assert stopped['status'] == 'paused'
    assert stopped['steps_completed'] == 2
    final = run_protocol(parent, phase, protocol, platform='Reference', resume=True)
    assert final['status'] == 'completed' and final['checkpoint_reload'] == 'PASS'
assert abs(final['time_ps']-.098) < 1e-10
wet = load_sample('equilibration/sample.json')
export_bundle(wet, 'equilibration/structure.cif', sorted(Path('equilibration/snapshots').glob('*/coordinates.npz')), 'wet-analysis')
prepare_film('equilibration', 'film', lineage_id='synthetic-drying')
assert run_fresh('film', 'dry', runtime_limit_hours=0)['status'] == 'PAUSED_RUNTIME_LIMIT'
assert run_resume('film', 'dry')['status'] == 'COMPLETED'
extension = continue_run('film', 'dry', 'continued', additional_duration_ps=.002)
assert abs(extension['completed_ps']-.006) < 1e-12
branch = migrate_run('film', 'continued', 'branch', additional_duration_ps=.002,
                     lineage_id='synthetic-portable-branch', seed=79, platform='Reference')
assert branch['status'] == 'COMPLETED'
assert branch['preflight']['reference_comparison']['status'] == 'PASS'
prepared_branch = Path(branch['prepared_dir'])
dry_sample = load_sample(prepared_branch/'sample.json')
assert dry_sample['lineage_id'] == 'synthetic-portable-branch'
frames = sorted(Path('branch').glob('segment-*/coordinates.npz'))
export_bundle(dry_sample, prepared_branch/'structure.cif', frames, 'dry-analysis',
              periodic_axes=(0,1), radii_by_element={'C':.17})
bundle = load_bundle(dry_sample, 'dry-analysis/coordinates.npz', 'dry-analysis/topology.json')
assert all(frame_metrics(bundle, i, dry_sample['analysis'])[0]['molecule_count']==3 for i in range(len(frames)))
assert abs(bundle['time_ps'][-1]-.008) < 1e-12
assert run_resume(prepared_branch, 'branch')['status'] == 'COMPLETED'
'''
            result = subprocess.run([sys.executable, '-c', script], cwd=root,
                                    env=dict(os.environ, PYTHONPATH=''), capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
