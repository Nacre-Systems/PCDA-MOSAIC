import copy
import json
from pathlib import Path
import tempfile
import unittest

from workflow_config import load_sample
from wet_simulation.prepare import prepare
from wet_simulation.protocol import run_protocol
from wet_simulation.run import run
from wet_analysis.export import export_bundle


ROOT = Path(__file__).resolve().parents[1]


class ProtocolAnalysisTests(unittest.TestCase):
    def test_bounded_runner_minimization_is_bound_to_analysis_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(ROOT/'examples/synthetic/sample.json', ROOT/'examples/synthetic/packed.cif', root/'prepared')
            run(root/'prepared', root/'first', steps=2, report_interval=1, platform='Reference')
            run(root/'prepared', root/'second', steps=2, report_interval=1, platform='Reference', minimize_iterations=1)
            with self.assertRaisesRegex(ValueError, 'run identity'):
                export_bundle(load_sample(root/'first/sample.json'), root/'first/structure.cif',
                              sorted((root/'second').glob('snapshots/*/coordinates.npz')), root/'analysis')
            self.assertFalse((root/'analysis').exists())

    def test_frames_from_a_different_protocol_cannot_be_relabelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(ROOT/'examples/synthetic/sample.json', ROOT/'examples/synthetic/packed.cif', root/'prepared')
            config = json.loads((ROOT/'examples/synthetic/protocols/pilot.json').read_text())
            run_protocol(root/'prepared', root/'first', config, platform='Reference')
            changed = copy.deepcopy(config)
            changed['seeds']['thermostat'] += 1
            run_protocol(root/'prepared', root/'second', changed, platform='Reference')
            first_sample = load_sample(root/'first/sample.json')
            frames = sorted((root/'second').glob('snapshots/*/coordinates.npz'))
            with self.assertRaisesRegex(ValueError, 'run identity'):
                export_bundle(first_sample, root/'first/structure.cif', frames, root/'analysis')
            self.assertFalse((root/'analysis').exists())


if __name__ == '__main__':
    unittest.main()
