"""Disposable Reference-platform checks; no claim of material validation."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import openmm as mm
from openmm import unit
from workflow_config import write_json
from wet_simulation.prepare import prepare
from drying_simulation.mobile import prepare_film, run_fresh, load_film


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'synthetic'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wet_fixture(root, *, eject=False):
    source = root / 'inputs'
    shutil.copytree(EXAMPLE, source)
    config = json.loads((source / 'sample.json').read_text())
    if eject:
        config['drying']['stop_when_solvent_at_most'] = 3
    write_json(source / 'sample.json', config)
    wet = root / 'wet'
    manifest = prepare(source / 'sample.json', source / 'packed.cif', wet)
    velocities = np.zeros((14, 3))
    if eject:
        velocities[10:12, 2] = 2000  # Artificial one-event deletion, not a physical temperature.
    np.save(wet / 'velocities.npy', velocities, allow_pickle=False)
    manifest['hashes']['velocities.npy'] = digest(wet / 'velocities.npy')
    write_json(wet / 'manifest.json', manifest)
    return wet


class DryingRunTests(unittest.TestCase):
    def test_preparation_preserves_velocities_parameters_and_parent_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wet = wet_fixture(root)
            before = {str(p.relative_to(wet)): digest(p) for p in wet.rglob('*') if p.is_file()}
            film = root / 'film'
            manifest = prepare_film(wet, film, lineage_id='replica-drying')
            sample, system, top, positions, loaded = load_film(film)
            self.assertEqual(manifest['lineage_id'], 'replica-drying')
            self.assertEqual(manifest['parent_lineage_id'], 'synthetic-fresh-1')
            np.testing.assert_array_equal(np.load(film / 'velocities.npy'), np.zeros((14, 3)))
            np.testing.assert_allclose(sample['box_nm'], [6, 6, 24])
            self.assertEqual(manifest['molecule_ids'], list(range(7)))
            self.assertFalse(any(isinstance(f, mm.MonteCarloBarostat) for f in system.getForces()))
            self.assertEqual(before, {str(p.relative_to(wet)): digest(p) for p in wet.rglob('*') if p.is_file()})
            with self.assertRaises(FileExistsError):
                prepare_film(wet, film, lineage_id='another')
            with self.assertRaisesRegex(ValueError, 'lineage'):
                prepare_film(wet, root / 'same-lineage', lineage_id='synthetic-fresh-1')

    def test_bounded_fresh_run_commits_finite_snapshots_and_checkpoint_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = root / 'film'
            prepare_film(wet_fixture(root), film, lineage_id='bounded-test')
            result = run_fresh(film, root / 'run', platform='Reference')
            self.assertEqual(result['status'], 'COMPLETED')
            self.assertEqual(result['completion_reason'], 'TIME_CAP_REACHED')
            self.assertEqual(result['completed_ps'], .004)
            self.assertEqual(result['solvent_remaining'], 4)
            segments = sorted((root / 'run').glob('segment-*'))
            self.assertEqual(len(segments), 3)
            meta = json.loads((segments[-1] / 'metadata.json').read_text())
            self.assertEqual(meta['lineage_id'], 'bounded-test')
            self.assertEqual(meta['engine_version'], mm.__version__)
            self.assertEqual(meta['platform'], 'Reference')
            self.assertEqual(meta['sample_identity'], result['sample_identity'])
            for name, expected in meta['hashes'].items():
                self.assertEqual(digest(segments[-1] / name), expected)
            with np.load(segments[-1] / 'coordinates.npz') as data:
                self.assertTrue(np.isfinite(data['positions_nm']).all())
                np.testing.assert_array_equal(data['source_atom_indices'], np.arange(14))
                np.testing.assert_array_equal(data['molecule_ids'], np.arange(7))
            with self.assertRaises(FileExistsError):
                run_fresh(film, root / 'run', platform='Reference')

    def test_collection_preserves_original_ids_and_survivor_velocities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = root / 'film'
            prepare_film(wet_fixture(root, eject=True), film, lineage_id='artificial-ejection')
            result = run_fresh(film, root / 'run', platform='Reference')
            self.assertEqual(result['completion_reason'], 'SOLVENT_TARGET_REACHED')
            self.assertEqual(result['completed_ps'], .002)
            self.assertEqual(result['solvent_remaining'], 3)
            events = json.loads((root / 'run' / 'removals.json').read_text())
            self.assertEqual(events[0]['molecule_ids'], [5])
            last = sorted((root / 'run').glob('segment-*'))[-1]
            with np.load(last / 'coordinates.npz') as data:
                np.testing.assert_array_equal(data['molecule_ids'], [0, 1, 2, 3, 4, 6])
                np.testing.assert_array_equal(data['source_atom_indices'], list(range(10)) + [12, 13])
                self.assertTrue(np.all(np.abs(data['velocities_nm_ps'][:6, 2]) > 100))

    def test_invalid_collection_schedule_and_margin_fail_before_output(self):
        for changes in [{'duration_ps': .003}, {'collection_interval_ps': .0015},
                        {'periodic_z_margin_nm': 0}, {'solute_collection_margin_nm': 2}]:
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / 'inputs'
                shutil.copytree(EXAMPLE, source)
                config = json.loads((source / 'sample.json').read_text())
                config['drying'].update(changes)
                write_json(source / 'sample.json', config)
                prepare(source / 'sample.json', source / 'packed.cif', root / 'wet')
                with self.assertRaises(ValueError):
                    prepare_film(root / 'wet', root / 'film', lineage_id='invalid-test')
                self.assertFalse((root / 'film').exists())

    def test_corruption_fails_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = root / 'film'
            prepare_film(wet_fixture(root), film, lineage_id='corruption-test')
            with (film / 'positions.npy').open('ab') as handle:
                handle.write(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'hash'):
                run_fresh(film, root / 'run')
            self.assertFalse((root / 'run').exists())


if __name__ == '__main__':
    unittest.main()
