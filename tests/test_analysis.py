"""Small analytical cases catch identity, PBC, normalization and memory mistakes."""
import json
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import wet_analysis.core as wet
import drying_analysis.core as dry


class AnalysisTests(unittest.TestCase):
    def test_unique_contacts_pbc_and_count_normalization(self):
        xyz = np.array([[.01, 0, 0], [.02, 0, 0], [1.99, 0, 0], [1.98, 0, 0], [1, 1, 1]])
        pairs = wet.contact_pairs(xyz, [2, 2, 2], .1, ['alpha', 'alpha', 'Z', 'Z', 'alone'])
        self.assertEqual(pairs, {('Z', 'alpha')})
        result = wet.graph_metrics(pairs, ['alone', 'alpha', 'Z', 'extra'])
        self.assertEqual(result['contact_pair_count'], 1)
        self.assertEqual(result['largest_cluster'], 2)
        self.assertEqual(result['monomer_count'], 2)
        self.assertEqual(result['monomer_fraction'], .5)
        self.assertAlmostEqual(result['contact_pair_fraction'], 1 / 6)
        self.assertEqual(wet.contact_pairs(xyz, [2, 2, 2], .1, ['a', 'a', 'b', 'b', 'c'], (1, 2)), set())

    def test_invalid_coordinates_and_unknown_molecules_fail(self):
        with self.assertRaises(ValueError):
            wet.contact_pairs([[np.nan, 0, 0]], [2, 2, 2], .1, ['a'])
        with self.assertRaises(ValueError):
            wet.graph_metrics({('a', 'missing')}, ['a', 'b'])

    def test_constant_acf_is_undefined_and_ordered_blocks_detect_shift(self):
        self.assertEqual(wet.autocorrelation([3, 3, 3]), [None, None, None])
        np.testing.assert_allclose(wet.autocorrelation([1, -1, 1, -1]), [1, -.75, .5, -.25])
        values = np.r_[np.tile([0., 1.], 20), np.tile([10., 11.], 20)]
        result = wet.stationarity(np.arange(80.) * 2, values, block_size=10, permutations=999, seed=4)
        self.assertLess(result['p_mean'], .05)
        self.assertEqual(result['block_duration_ps'], 20)
        with self.assertRaisesRegex(ValueError, 'regular'):
            wet.stationarity([0, 1, 3, 4], [0, 1, 0, 1], block_size=1)

    def test_surface_uses_explicit_radii_and_intramolecular_reference(self):
        x = np.array([[0., 0, 0], [.3, 0, 0]])
        area, reference = dry.head_surface(x, [.152, .152], ['a', 'b'], [0, 1], [10, 10, 10], (0, 1), probe_nm=.14, surface_points=3840)
        np.testing.assert_allclose(area / reference, [(1 + .3 / (.292 * 2)) / 2] * 2, atol=.002)
        same, isolated = dry.head_surface(x, [.152, .152], ['a', 'a'], [0, 1], [10, 10, 10], (0, 1), probe_nm=.14, surface_points=3840)
        np.testing.assert_allclose(same, isolated)
        shifted = x.copy(); shifted[1, 0] += 10
        shifted_area, _ = dry.head_surface(shifted, [.152, .152], ['a', 'b'], [0, 1], [10, 10, 10], (0, 1), probe_nm=.14, surface_points=3840)
        np.testing.assert_allclose(shifted_area, area)

    def test_memory_preserves_contact_identity_rebinding_and_lineage(self):
        contacts = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]], bool)
        axes = np.tile([[[1., 0, 0], [1., 0, 0], [1., 0, 0]]], (3, 1, 1))
        rows = dry.memory_curves([0, 1, 2], ['branch'] * 3, contacts, axes, max_lag_fraction=1)
        self.assertEqual(rows[2]['contact'], 1)
        self.assertEqual(rows[2]['sampled_continuous'], 0)
        self.assertEqual(rows[2]['orientation'], 1)
        branched = dry.memory_curves([0, 1, 2], ['first', 'second', 'second'], contacts, axes, max_lag_fraction=1)
        self.assertEqual(branched[1]['origins'], 1)
        self.assertEqual(len(branched), 2)
        with self.assertRaisesRegex(ValueError, 'regular'):
            dry.memory_curves([0, 1, 3], ['one'] * 3, contacts, axes)
        with self.assertRaises(ValueError):
            dry.memory_curves([0, 1, 2], ['a', 'b', 'a'], contacts, axes)

    def test_crossing_remains_bounded_censored_or_missing(self):
        self.assertEqual(dry.first_crossing([0, 5], [1, .1]), {
            'status': 'below_resolution', 'estimate_ps': None, 'lower_ps': 0., 'upper_ps': 5., 'later_rebound': False})
        censored = dry.first_crossing([0, 5, 10], [1, .9, .8])
        self.assertEqual(censored['status'], 'right_censored')
        self.assertIsNone(censored['estimate_ps'])
        self.assertEqual(censored['lower_ps'], 10)
        self.assertEqual(dry.first_crossing([0, 5], [None, None])['status'], 'insufficient')
        self.assertEqual(dry.first_crossing([0, 5, 10], [1, None, .8])['status'], 'insufficient')
        self.assertEqual(dry.first_crossing([0, 5, 10], [1, None, .2])['status'], 'insufficient')
        crossing = dry.first_crossing([0, 5, 10, 15], [1, .8, .2, .9])
        self.assertEqual((crossing['lower_ps'], crossing['upper_ps']), (5, 10))
        self.assertTrue(crossing['later_rebound'])
        with self.assertRaises(ValueError):
            dry.first_crossing([0, 5, 4], [1, .8, .2])

    def test_explicit_bundle_selects_names_counts_and_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            np.savez(p / 'coordinates.npz', positions_nm=np.array([[[.01, 0, 0], [.11, 0, 0], [1.99, 0, 0], [1.89, 0, 0]]]), box_nm=[[2, 2, 2]], time_ps=[0.], lineage_ids=['origin'])
            metadata = {'schema_version': 1, 'sample_id': 'distinct-sample', 'lineage_id': 'origin', 'periodic_axes': [0, 1, 2], 'coordinate_convention': 'molecules_unwrapped', 'molecules': [
                {'id': 'm8', 'species': 'QX', 'atom_indices': [0, 1], 'atom_names': ['H', 'T'], 'radii_nm': [.1, .1]},
                {'id': 'm2', 'species': 'QX', 'atom_indices': [2, 3], 'atom_names': ['H', 'T'], 'radii_nm': [.1, .1]}]}
            (p / 'topology.json').write_text(json.dumps(metadata))
            from openmm import app, unit
            template_top = app.Topology(); chain = template_top.addChain(); residue = template_top.addResidue('QX', chain)
            for name in ['H', 'T']:
                template_top.addAtom(name, app.element.carbon, residue)
            with (p / 'QX.pdb').open('w') as stream:
                app.PDBFile.writeFile(template_top, np.array([[0., 0, 0], [.1, 0, 0]]) * unit.nanometer, stream)
            sample = {'_base_dir': str(p), 'sample_id': 'distinct-sample', 'lineage_id': 'origin', 'species': [{'name': 'QX', 'role': 'solute', 'count': 2, 'template_pdb': 'QX.pdb', 'selections': {'contact': ['H', 'T'], 'head': ['H'], 'axis': ['H', 'T']}}], 'analysis': {'contact_cutoff_nm': .2, 'head_contact_cutoff_nm': .2}}
            bundle = wet.load_bundle(sample, p / 'coordinates.npz', p / 'topology.json')
            result, axes = wet.frame_metrics(bundle, 0, sample['analysis'])
            self.assertEqual(result['contact_pairs'], [['m2', 'm8']])
            self.assertEqual(result['monomer_fraction'], 0)
            self.assertEqual(result['global_axis_order'], 1)
            self.assertEqual(axes.shape, (2, 3))
            bundle['positions_nm'][0, 1] = [1.51, 1., 0]
            _, axes = wet.frame_metrics(bundle, 0, sample['analysis'])
            np.testing.assert_allclose(axes[0], [1.5 / np.sqrt(3.25), 1 / np.sqrt(3.25), 0])
            sample['species'][0]['count'] = 3
            with self.assertRaisesRegex(ValueError, 'count'):
                wet.load_bundle(sample, p / 'coordinates.npz', p / 'topology.json')
            sample['species'][0]['count'] = 2
            template_top.addAtom('U', app.element.hydrogen, residue)
            with (p / 'QX.pdb').open('w') as stream:
                app.PDBFile.writeFile(template_top, np.array([[0., 0, 0], [.1, 0, 0], [.2, 0, 0]]) * unit.nanometer, stream)
            with self.assertRaisesRegex(ValueError, 'complete'):
                wet.load_bundle(sample, p / 'coordinates.npz', p / 'topology.json')
            metadata['molecules'][0]['atom_indices'] = [0, 2]
            (p / 'topology.json').write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                wet.load_bundle(sample, p / 'coordinates.npz', p / 'topology.json')

class AnalysisBridgeTests(unittest.TestCase):
    def test_saved_frames_bridge_cli_and_reject_overwrite(self):
        from wet_analysis.export import export_bundle
        from openmm import app, unit, Vec3
        from workflow_config import load_sample, template_path, sample_identity
        sample_path = Path(__file__).resolve().parents[1] / 'examples' / 'synthetic' / 'sample.json'
        sample = load_sample(sample_path)
        top = app.Topology(); chain = top.addChain(); positions = []
        for species in sample['species']:
            template = app.PDBFile(str(template_path(sample, species, 'template_pdb')))
            for _ in range(species['count']):
                residue = top.addResidue(species['name'], chain)
                for atom in template.topology.atoms():
                    top.addAtom(atom.name, atom.element, residue)
                    positions.append([len(positions) * .07, 0, 0])
        top.setPeriodicBoxVectors((Vec3(5, 0, 0), Vec3(0, 5, 0), Vec3(0, 0, 5)) * unit.nanometer)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with (folder / 'structure.cif').open('w') as stream:
                app.PDBxFile.writeFile(top, np.array(positions) * unit.nanometer, stream)
            frames = []
            for frame_index in range(4):
                directory = folder / f'segment-{frame_index}'; directory.mkdir()
                p = directory / 'coordinates.npz'; frames.append(p)
                np.savez(p, positions_nm=np.array(positions), source_atom_indices=np.arange(len(positions)), box_vectors_nm=np.eye(3)*5, time_ps=float(frame_index))
                (directory / 'metadata.json').write_text(json.dumps({'sample_id': sample['sample_id'], 'lineage_id': sample['lineage_id'], 'time_ps': frame_index, 'sample_identity': sample_identity(sample), 'hashes': {'coordinates.npz': hashlib.sha256(p.read_bytes()).hexdigest()}}))
            destination = folder / 'analysis-input'
            export_bundle(sample, folder / 'structure.cif', frames, destination, periodic_axes=(0, 1, 2), radii_by_element={'H': .12, 'C': .17, 'O': .152, 'Ar': .188})
            bundle = wet.load_bundle(sample, destination / 'coordinates.npz', destination / 'topology.json')
            self.assertEqual(len(bundle['positions_nm']), 4)
            self.assertEqual(len(bundle['molecule_ids']), sum(s['count'] for s in sample['species'] if s['role'] == 'solute'))
            self.assertTrue(np.isfinite(bundle['radii_nm']).all())
            with self.assertRaises(FileExistsError):
                export_bundle(sample, folder / 'structure.cif', frames, destination)
            for module in ('wet_analysis', 'drying_analysis'):
                output = folder / f'{module}.json'
                command = [sys.executable, '-m', module, '--sample', str(sample_path), '--coordinates', str(destination / 'coordinates.npz'), '--topology', str(destination / 'topology.json'), '--output', str(output)]
                completed = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                result = json.loads(output.read_text())
                self.assertEqual(result['sample_id'], sample['sample_id'])
                self.assertEqual(len(result['frames']), 4)
                repeated = subprocess.run(command, capture_output=True, text=True)
                self.assertNotEqual(repeated.returncode, 0)
                self.assertEqual(json.loads(output.read_text()), result)
            broken = folder / 'broken'; broken.mkdir()
            np.savez(broken / 'coordinates.npz', positions_nm=np.array(positions)[1:], source_atom_indices=np.arange(1, len(positions)), box_vectors_nm=np.eye(3)*5, time_ps=0.)
            (broken / 'metadata.json').write_text(json.dumps({'sample_id': sample['sample_id'], 'lineage_id': sample['lineage_id'], 'time_ps': 0, 'sample_identity': sample_identity(sample), 'hashes': {'coordinates.npz': hashlib.sha256((broken / 'coordinates.npz').read_bytes()).hexdigest()}}))
            with self.assertRaisesRegex(ValueError, 'solute|partial'):
                export_bundle(sample, folder / 'structure.cif', [broken / 'coordinates.npz'], folder / 'bad-output')

    def test_bonded_unwrapping_keeps_long_axes(self):
        from wet_analysis.export import unwrap_molecules
        molecule = {'atom_indices': [0, 1, 2, 3], 'bonds': [[0, 1], [1, 2], [2, 3]]}
        result = unwrap_molecules([[1.9, 0, 0], [.5, 0, 0], [1.1, 0, 0], [1.7, 0, 0]], [2, 2, 2], [molecule], (0, 1, 2))
        np.testing.assert_allclose(result[:, 0], [1.9, 2.5, 3.1, 3.7])
        with self.assertRaisesRegex(ValueError, 'connected'):
            unwrap_molecules([[0, 0, 0], [.1, 0, 0]], [2, 2, 2], [{'atom_indices': [0, 1], 'bonds': []}], (0, 1, 2))

    def test_export_rejects_corrupt_saved_frame(self):
        from wet_analysis.export import export_bundle
        from workflow_config import load_sample, sample_identity
        example = Path(__file__).resolve().parents[1] / 'examples' / 'synthetic'
        sample = load_sample(example / 'sample.json')
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            np.savez(folder / 'coordinates.npz', positions_nm=np.zeros((14, 3)), source_atom_indices=np.arange(14), box_vectors_nm=np.eye(3)*6, time_ps=0.)
            (folder / 'metadata.json').write_text(json.dumps({'sample_id': sample['sample_id'], 'lineage_id': sample['lineage_id'], 'sample_identity': sample_identity(sample), 'hashes': {'coordinates.npz': '0' * 64}}))
            with self.assertRaisesRegex(ValueError, 'hash'):
                export_bundle(sample, example / 'packed.cif', [folder / 'coordinates.npz'], folder / 'output')
            self.assertFalse((folder / 'output').exists())
            metadata = json.loads((folder / 'metadata.json').read_text())
            metadata['hashes']['coordinates.npz'] = hashlib.sha256((folder / 'coordinates.npz').read_bytes()).hexdigest()
            metadata['sample_identity'] = 'foreign-configuration'
            (folder / 'metadata.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'identity'):
                export_bundle(sample, example / 'packed.cif', [folder / 'coordinates.npz'], folder / 'other-output')


if __name__ == '__main__':
    unittest.main()
