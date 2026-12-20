"""Executable restart contracts on tiny artificial Reference systems."""
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import openmm as mm
from drying_simulation import mobile
from tests.test_drying_run import wet_fixture, digest
from workflow_config import write_json


def film_fixture(root, *, eject=False, initialization=None):
    wet = wet_fixture(root, eject=eject)
    if initialization is not None:
        sample = json.loads((wet / 'sample.json').read_text())
        sample['drying']['initialization'] = initialization
        write_json(wet / 'sample.json', sample)
        from workflow_config import load_sample, sample_identity
        manifest = json.loads((wet / 'manifest.json').read_text())
        manifest['sample_identity'] = sample_identity(load_sample(wet / 'sample.json'))
        manifest['hashes']['sample.json'] = digest(wet / 'sample.json')
        write_json(wet / 'manifest.json', manifest)
    film = root / 'film'
    mobile.prepare_film(wet, film, lineage_id='restart-fixture')
    return film


def last_segment(run):
    return max(run.glob('segment-*'), key=lambda p: int(p.name[8:]))


def state_arrays(run):
    with np.load(last_segment(run) / 'coordinates.npz') as z:
        return {name: z[name].copy() for name in z.files}


def refresh_hash(segment, filename):
    meta = json.loads((segment / 'metadata.json').read_text())
    meta['hashes'][filename] = digest(segment / filename)
    write_json(segment / 'metadata.json', meta)
    # Semantic-corruption tests deliberately rebind byte checksums to reach the
    # independent physics/state checks, rather than stop at a stale digest.
    receipt_path = segment.parent / 'progress.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['step'] == meta['step']:
            receipt['metadata_sha256'] = digest(segment / 'metadata.json')
            write_json(receipt_path, receipt)


class DryingRestartTests(unittest.TestCase):
    def test_native_pause_resume_matches_uninterrupted_reference_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            uninterrupted = root / 'uninterrupted'
            mobile.run_fresh(film, uninterrupted)
            paused = root / 'paused'
            result = mobile.run_fresh(film, paused, runtime_limit_hours=0)
            self.assertEqual(result['status'], 'PAUSED_RUNTIME_LIMIT')
            self.assertEqual(result['completed_ps'], .002)
            first = digest(last_segment(paused) / 'checkpoint.chk')
            result = mobile.run_resume(film, paused)
            self.assertEqual(result['status'], 'COMPLETED')
            self.assertEqual(first, digest(paused / 'segment-000000000002' / 'checkpoint.chk'))
            for name, expected in state_arrays(uninterrupted).items():
                np.testing.assert_allclose(state_arrays(paused)[name], expected, rtol=0, atol=1e-12)
            before = {str(p.relative_to(paused)): digest(p) for p in paused.rglob('*') if p.is_file()}
            self.assertEqual(mobile.run_resume(film, paused)['completed_ps'], .004)
            self.assertEqual(before, {str(p.relative_to(paused)): digest(p) for p in paused.rglob('*') if p.is_file()})

    def test_native_continuation_after_deletion_uses_explicit_tighter_target_and_preserves_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root, eject=True)
            parent = root / 'parent'
            mobile.run_fresh(film, parent)
            before = {str(p.relative_to(parent)): digest(p) for p in parent.rglob('*') if p.is_file()}
            child = root / 'child'
            result = mobile.continue_run(film, parent, child, additional_duration_ps=.002,
                                         stop_when_solvent_at_most=2)
            self.assertEqual(result['completed_ps'], .004)
            self.assertEqual(result['parent_time_ps'], .002)
            self.assertEqual(result['target_ps'], .004)
            self.assertEqual(result['lineage_id'], 'restart-fixture')
            np.testing.assert_array_equal(state_arrays(child)['molecule_ids'], [0, 1, 2, 3, 4, 6])
            self.assertEqual(before, {str(p.relative_to(parent)): digest(p) for p in parent.rglob('*') if p.is_file()})
            shutil.rmtree(parent)
            self.assertEqual(mobile.run_resume(film, child)['status'], 'COMPLETED')
            for duration, target in [(0, 1), (.001, 1), (.002, 4), (.002, 2.5)]:
                with self.subTest(duration=duration, target=target), self.assertRaises(ValueError):
                    mobile.continue_run(film, child, root / 'invalid', additional_duration_ps=duration,
                                        stop_when_solvent_at_most=target)
            self.assertFalse((root / 'invalid').exists())

    def test_restart_rejects_corrupt_checkpoint_runtime_physics_and_atom_identity(self):
        for mutation in ('checkpoint', 'runtime', 'system', 'ids', 'time', 'seed', 'integrator', 'input'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                film = film_fixture(root)
                run = root / 'run'
                mobile.run_fresh(film, run, runtime_limit_hours=0)
                segment = last_segment(run)
                meta = json.loads((segment / 'metadata.json').read_text())
                if mutation == 'checkpoint':
                    (segment / 'checkpoint.chk').write_bytes(b'corrupt binary')
                elif mutation in ('runtime', 'seed'):
                    meta['engine_version' if mutation == 'runtime' else 'context_seed'] = 'wrong' if mutation == 'runtime' else 900
                    write_json(segment / 'metadata.json', meta)
                elif mutation in ('ids', 'time'):
                    arrays = state_arrays(run)
                    if mutation == 'ids':
                        arrays['source_atom_indices'][0:2] = [1, 0]
                    else:
                        arrays['time_ps'] += .001
                    np.savez_compressed(segment / 'coordinates.npz', **arrays)
                    refresh_hash(segment, 'coordinates.npz')
                elif mutation == 'system':
                    system = mm.XmlSerializer.deserialize((segment / 'system.xml').read_text())
                    system.setParticleMass(0, 100)
                    (segment / 'system.xml').write_text(mm.XmlSerializer.serialize(system))
                    refresh_hash(segment, 'system.xml')
                elif mutation == 'integrator':
                    it = mm.XmlSerializer.deserialize((segment / 'integrator.xml').read_text())
                    it.setRandomNumberSeed(900)
                    (segment / 'integrator.xml').write_text(mm.XmlSerializer.serialize(it))
                    refresh_hash(segment, 'integrator.xml')
                else:
                    sample = json.loads((film / 'sample.json').read_text())
                    sample['drying']['temperature_K'] = 310
                    write_json(film / 'sample.json', sample)
                with self.assertRaises((ValueError, mm.OpenMMException)):
                    mobile.run_resume(film, run)
                self.assertEqual(len(list(run.glob('segment-*'))), 2)

    def test_pending_is_ignored_but_committed_gap_and_number_mismatch_fail(self):
        for damage in ('pending', 'missing', 'renamed', 'incomplete'):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                film = film_fixture(root)
                run = root / 'run'
                mobile.run_fresh(film, run, runtime_limit_hours=0)
                if damage == 'pending':
                    pending = run / '.pending-interrupted'
                    pending.mkdir()
                    (pending / 'checkpoint.chk').write_bytes(b'partial')
                    self.assertEqual(mobile.run_resume(film, run)['status'], 'COMPLETED')
                    self.assertTrue(pending.exists())
                else:
                    if damage == 'missing':
                        shutil.rmtree(run / 'segment-000000000000')
                    elif damage == 'renamed':
                        last_segment(run).rename(run / 'segment-10000')
                    else:
                        (run / 'segment-000000000004').mkdir()
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        mobile.run_resume(film, run)

    def test_lock_and_disk_pause_prevent_uncommitted_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            run = root / 'run'
            mobile.run_fresh(film, run, runtime_limit_hours=0)
            with (run / '.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    mobile.run_resume(film, run)
            result = mobile.run_resume(film, run, minimum_free_gib=1e12)
            self.assertEqual(result['status'], 'PAUSED_DISK_LIMIT')
            self.assertEqual(result['completed_ps'], .002)
            self.assertEqual(len(list(run.glob('segment-*'))), 2)
            self.assertEqual(mobile.run_resume(film, run)['status'], 'COMPLETED')

    def test_portable_branch_is_explicit_verified_new_lineage_and_natively_resumable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            parent = root / 'parent'
            mobile.run_fresh(film, parent)
            # A validly recorded but foreign checkpoint must never be loaded by migration.
            segment = last_segment(parent)
            (segment / 'checkpoint.chk').write_bytes(b'foreign GPU checkpoint')
            refresh_hash(segment, 'checkpoint.chk')
            branch = root / 'branch'
            result = mobile.migrate_run(film, parent, branch, additional_duration_ps=.004,
                                        lineage_id='portable-new-lineage', seed=79,
                                        platform='Reference', runtime_limit_hours=0)
            self.assertEqual(result['status'], 'PAUSED_RUNTIME_LIMIT')
            self.assertEqual(result['lineage_id'], 'portable-new-lineage')
            self.assertEqual(result['restart_mode'], 'portable_state_branch')
            self.assertEqual(result['preflight']['reference_comparison']['status'], 'PASS')
            self.assertTrue(result['preflight']['production_probe_discarded'])
            prepared = Path(result['prepared_dir'])
            self.assertEqual(mobile.load_film(prepared)[0]['lineage_id'], 'portable-new-lineage')
            self.assertEqual(mobile.run_resume(prepared, branch)['completed_ps'], .008)
            meta = json.loads((last_segment(branch) / 'metadata.json').read_text())
            self.assertEqual(meta['context_seed'], 79)

    def test_portable_invalid_lineage_seed_and_energy_reference_fail_before_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            parent = root / 'parent'
            mobile.run_fresh(film, parent)
            for lineage, seed in [('restart-fixture', 79), ('new', 3), ('new', 0)]:
                with self.subTest(lineage=lineage, seed=seed), self.assertRaises(ValueError):
                    mobile.migrate_run(film, parent, root / 'bad', additional_duration_ps=.002,
                                       lineage_id=lineage, seed=seed, platform='Reference')
                self.assertFalse((root / 'bad').exists())
            segment = last_segment(parent)
            with np.load(segment / 'reference.npz') as z:
                reference = {k: z[k].copy() for k in z.files}
            reference['forces_kj_mol_nm'] += 1000
            np.savez_compressed(segment / 'reference.npz', **reference)
            refresh_hash(segment, 'reference.npz')
            with self.assertRaisesRegex(ValueError, 'energy/force'):
                mobile.migrate_run(film, parent, root / 'bad', additional_duration_ps=.002,
                                   lineage_id='new', seed=79, platform='Reference')
            self.assertFalse(list((root / 'bad').glob('segment-*')))

    def test_explicit_fresh_minimization_thermal_pilot_and_probe_are_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root, initialization={'velocity_mode': 'thermal',
                'minimize_tolerance_kj_mol_nm': 10, 'minimize_max_iterations': 2,
                'pilot_duration_ps': .002, 'pilot_temperature_bounds_K': [0, 2000],
                'preflight_steps': 2})
            run = root / 'run'
            result = mobile.run_fresh(film, run, runtime_limit_hours=0)
            self.assertEqual(result['status'], 'PAUSED_RUNTIME_LIMIT')
            self.assertEqual(json.loads((run / 'pilot.json').read_text())['status'], 'PASS')
            self.assertEqual(json.loads((run / 'preflight.json').read_text())['disposable_steps'], 2)
            self.assertEqual(json.loads((run / 'segment-000000000000' / 'metadata.json').read_text())['context_seed'], 4)
            self.assertTrue(np.any(state_arrays(run)['velocities_nm_ps'] != 0))
            self.assertEqual(mobile.run_resume(film, run)['status'], 'COMPLETED')

    def test_interval_records_do_not_duplicate_history_and_binding_is_rechecked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            parent = root / 'parent'
            mobile.run_fresh(film, parent)
            rows = [read for p in sorted(parent.glob('segment-*'))
                    for read in json.loads((p / 'metrics.json').read_text())]
            self.assertEqual([row['time_ps'] for row in rows], [.002, .004])
            child = root / 'child'
            mobile.continue_run(film, parent, child, additional_duration_ps=.004, runtime_limit_hours=0)
            (child / 'restart' / 'state.xml').write_text('corrupt bound parent')
            with self.assertRaisesRegex(ValueError, 'hash|bound|parent'):
                mobile.run_resume(film, child)

    def test_final_status_crash_recovers_and_native_continuation_matches_direct_checkpoint(self):
        from openmm import unit
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            parent = root / 'parent'
            mobile.run_fresh(film, parent)
            segment = last_segment(parent)
            system = mm.XmlSerializer.deserialize((segment / 'system.xml').read_text())
            it = mm.XmlSerializer.deserialize((segment / 'integrator.xml').read_text())
            context = mm.Context(system, it, mm.Platform.getPlatformByName('Reference'))
            context.loadCheckpoint((segment / 'checkpoint.chk').read_bytes())
            it.step(2)
            expected = context.getState(getPositions=True, getVelocities=True)
            expected_x = expected.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            expected_v = expected.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
            del context, it
            child = root / 'child'
            mobile.continue_run(film, parent, child, additional_duration_ps=.002)
            np.testing.assert_allclose(state_arrays(child)['positions_nm'], expected_x, rtol=0, atol=1e-12)
            np.testing.assert_allclose(state_arrays(child)['velocities_nm_ps'], expected_v, rtol=0, atol=1e-12)
            status = json.loads((child / 'run.json').read_text())
            status['status'] = 'RUNNING'
            write_json(child / 'run.json', status)
            (child / 'final.cif').unlink()
            self.assertEqual(mobile.run_resume(film, child)['status'], 'COMPLETED')
            self.assertTrue((child / 'final.cif').is_file())

    def test_portable_state_disagreement_and_failed_probe_never_commit_production(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            parent = root / 'parent'
            mobile.run_fresh(film, parent)
            # Integration remains real; this models a failed disposable admission gate.
            with patch('drying_simulation.restart.preflight', side_effect=ValueError('probe failed')):
                with self.assertRaisesRegex(ValueError, 'probe failed'):
                    mobile.migrate_run(film, parent, root / 'blocked', additional_duration_ps=.002,
                                       lineage_id='new', seed=79, platform='Reference')
            self.assertFalse(list((root / 'blocked').glob('segment-*')))
            segment = last_segment(parent)
            import re
            state = (segment / 'state.xml').read_text()
            (segment / 'state.xml').write_text(re.sub(r'time="[^"]+"', 'time="9"', state, count=1))
            refresh_hash(segment, 'state.xml')
            with self.assertRaisesRegex(ValueError, 'time'):
                mobile.migrate_run(film, parent, root / 'bad-state', additional_duration_ps=.002,
                                   lineage_id='new', seed=79, platform='Reference')
            self.assertFalse(list((root / 'bad-state').glob('segment-*')))

    def test_pilot_resume_uses_committed_temperatures_and_failed_gate_is_not_completed(self):
        for bounds, passes in [([0, 2000], True), ([1000, 2000], False)]:
            with self.subTest(bounds=bounds), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                film = film_fixture(root, initialization={'velocity_mode': 'thermal',
                    'pilot_duration_ps': .004, 'pilot_temperature_bounds_K': bounds})
                run = root / 'run'
                mobile.run_fresh(film, run, runtime_limit_hours=0)
                if passes:
                    mobile.run_resume(film, run)
                    pilot = json.loads((run / 'pilot.json').read_text())
                    metrics = json.loads((run / 'metrics.json').read_text())
                    self.assertAlmostEqual(pilot['mean_temperature_K'], np.mean([r['temperature_K'] for r in metrics]))
                else:
                    with self.assertRaisesRegex(ValueError, 'Pilot mean'):
                        mobile.run_resume(film, run)
                    self.assertEqual(last_segment(run).name, 'segment-000000000002')
                    self.assertEqual(json.loads((run / 'run.json').read_text())['status'], 'FAILED')

    def test_refused_completed_resume_keeps_all_existing_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            run = root / 'run'
            mobile.run_fresh(film, run)
            before = {str(p.relative_to(run)): digest(p) for p in run.rglob('*') if p.is_file()}
            with self.assertRaisesRegex(ValueError, 'runtime|platform'):
                mobile.run_resume(film, run, platform='CPU', platform_properties={'Threads': '1'})
            self.assertEqual(before, {str(p.relative_to(run)): digest(p) for p in run.rglob('*') if p.is_file()})

    def test_cli_exposes_bounded_native_and_explicit_portable_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            run = root / 'run'
            mobile.run_fresh(film, run)
            commands = [
                ['resume', str(film), str(run)],
                ['continue', str(film), str(run), str(root / 'child'), '--additional-duration-ps', '.002'],
                ['migrate', str(film), str(root / 'child'), str(root / 'branch'),
                 '--additional-duration-ps', '.002', '--lineage-id', 'cli-branch', '--seed', '81', '--platform', 'Reference'],
            ]
            for args in commands:
                result = subprocess.run([sys.executable, '-m', 'drying_simulation.mobile', *args],
                                        cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)['status'], 'COMPLETED')

    def test_progress_receipt_rejects_tail_rollback_but_accepts_commit_before_receipt_crash(self):
        for damage in ('truncate', 'receipt_lags'):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                film = film_fixture(root)
                run = root / 'run'
                mobile.run_fresh(film, run, runtime_limit_hours=0)
                if damage == 'truncate':
                    shutil.rmtree(last_segment(run))
                    with self.assertRaisesRegex(ValueError, 'receipt|progress|missing'):
                        mobile.run_resume(film, run)
                    self.assertEqual(len(list(run.glob('segment-*'))), 1)
                else:
                    initial = run / 'segment-000000000000'
                    meta = json.loads((initial / 'metadata.json').read_text())
                    write_json(run / 'progress.json', {'step': 0, 'sequence': 0,
                        'metadata_sha256': digest(initial / 'metadata.json'),
                        'identity_sha256': meta['identity_sha256']})
                    self.assertEqual(mobile.run_resume(film, run)['status'], 'COMPLETED')

    def test_disk_admission_projects_remaining_snapshots_above_the_free_space_floor(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            run = root / 'run'
            mobile.run_fresh(film, run, runtime_limit_hours=0)
            disk = shutil.disk_usage(run)
            with patch('drying_simulation.restart.shutil.disk_usage', return_value=type(disk)(disk.total, disk.total - 1, 1)):
                result = mobile.run_resume(film, run)
            self.assertEqual(result['status'], 'PAUSED_DISK_LIMIT')
            self.assertGreater(result['disk_admission']['projected_remaining_bytes'], 1)
            self.assertEqual(result['completed_ps'], .002)

    def test_fresh_disk_admission_fails_before_output_and_disposable_dynamics(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root, initialization={'velocity_mode': 'thermal', 'preflight_steps': 2})
            disk = shutil.disk_usage(root)
            with patch('drying_simulation.restart.shutil.disk_usage', return_value=type(disk)(disk.total, disk.total - 1, 1)):
                with self.assertRaisesRegex(OSError, 'initial checkpoint'):
                    mobile.run_fresh(film, root / 'blocked')
            self.assertFalse((root / 'blocked').exists())

    def test_context_construction_projects_supplied_positions_and_velocities_onto_constraints(self):
        from openmm import unit
        system = mm.System()
        system.addParticle(12)
        system.addParticle(12)
        system.addConstraint(0, 1, .15)
        sample = {'drying': {'temperature_K': 298.15, 'friction_per_ps': 1., 'dt_ps': .001},
                  'wet': {'constraint_tolerance': 1e-6}, 'seeds': {'velocities': 7}}
        context, it = mobile._context(system, np.array([[0., 0., 0.], [.2, 0., 0.]]),
                                     np.array([[1., 0., 0.], [-1., 0., 0.]]), sample, 'Reference', 42, 0.)
        state = context.getState(getPositions=True, getVelocities=True)
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        velocities = state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
        self.assertAlmostEqual(np.linalg.norm(positions[1] - positions[0]), .15, places=6)
        self.assertLess(abs(np.dot(velocities[1] - velocities[0], positions[1] - positions[0])), 1e-6)
        del context, it

    def test_historical_context_platform_defaults_and_explicit_overrides(self):
        self.assertEqual(mobile._platform_properties('CUDA', None),
                         {'Precision': 'mixed', 'DeviceIndex': '0', 'DisablePmeStream': 'true'})
        self.assertEqual(mobile._platform_properties('CPU', None), {'Threads': '2'})
        self.assertEqual(mobile._platform_properties('CUDA', {'Precision': 'double'}),
                         {'Precision': 'double', 'DeviceIndex': '0', 'DisablePmeStream': 'true'})
        self.assertEqual(mobile._platform_properties('Reference', None), {})

    def test_initial_commit_recovers_when_receipt_write_was_interrupted(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            film = film_fixture(root)
            run = root / 'run'

            def interrupted_write(path, data):
                if Path(path).name == 'progress.json':
                    raise OSError('injected initial receipt failure')
                write_json(path, data)

            with patch('drying_simulation.restart.write_json', side_effect=interrupted_write):
                with self.assertRaisesRegex(OSError, 'initial receipt'):
                    mobile.run_fresh(film, run)
            self.assertEqual(last_segment(run).name, 'segment-000000000000')
            self.assertEqual(mobile.run_resume(film, run)['status'], 'COMPLETED')


if __name__ == '__main__':
    unittest.main()
