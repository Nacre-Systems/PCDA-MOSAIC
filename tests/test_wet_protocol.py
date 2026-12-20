"""Stage scheduling and native restart tests use tiny real OpenMM systems."""
import ast
import copy
import importlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import openmm as mm
from openmm import unit

from tests.test_wet_simulation import make_inputs
from wet_simulation.prepare import prepare, load_prepared, digest

ROOT = Path(__file__).resolve().parents[1]


def tiny_protocol(kind='pilot'):
    protocol = {
        'schema_version': 1, 'kind': kind,
        'seeds': {'velocities': 41, 'thermostat': 42, 'barostat': 43},
        'restraints': {'AXQ': ['C1', 'C2']},
        'check_interval_ps': .002, 'coordinate_interval_ps': .002,
        'checkpoint_interval_ps': .004,
        'stages': [
            {'name': 'START', 'duration_ps': .004, 'dt_ps': .0005, 'restraint_k': 1000, 'barostat_frequency': 0},
            {'name': 'RELEASE', 'duration_ps': .004, 'dt_ps': .001, 'restraint_k': 10, 'barostat_frequency': 2},
            {'name': 'FREE', 'duration_ps': .008, 'dt_ps': .001, 'restraint_k': 0, 'barostat_frequency': 2}],
    }
    if kind == 'pilot':
        protocol.update(minimization={'tolerance_kj_mol_nm': 10., 'max_iterations': 20},
                        screen={'stage': 'FREE', 'temperature_tolerance_K': 10000.,
                                'density_relative_tolerance': 1., 'min_samples': 2})
    else:
        protocol['parent_admission'] = {'duration_ps': .016, 'require_pilot_screen': True}
    return protocol


class ProtocolCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        make_inputs(self.root)
        prepare(self.root/'sample.json', self.root/'packed.cif', self.root/'prepared')
        self.mod = importlib.import_module('wet_simulation.protocol')

    def run_protocol(self, output='pilot', config=None, **kwargs):
        return self.mod.run_protocol(self.root/'prepared', self.root/output, config or tiny_protocol(),
                                     platform='Reference', **kwargs)


class ProtocolTests(ProtocolCase):
    def test_partial_stage_and_boundary_native_resume_preserve_state(self):
        for pause in (3, 8):
            with self.subTest(pause=pause):
                name = f'pause-{pause}'
                result = self.run_protocol(name, stop_after_steps=pause)
                self.assertEqual(result['status'], 'paused')
                self.assertEqual(result['steps_completed'], pause)
                before = {p: digest(p) for p in (self.root/name).glob('segment-*/*') if p.is_file()}
                shutil.copytree(self.root/name, self.root/(name+'-copy'))
                self.run_protocol(name, resume=True)
                self.run_protocol(name+'-copy', resume=True)
                self.assertTrue(all(digest(p) == h for p,h in before.items()))
                a = mm.XmlSerializer.deserialize((self.root/name/'state.xml').read_text())
                b = mm.XmlSerializer.deserialize((self.root/(name+'-copy')/'state.xml').read_text())
                np.testing.assert_array_equal(a.getPositions(asNumpy=True)._value, b.getPositions(asNumpy=True)._value)
                np.testing.assert_array_equal(a.getVelocities(asNumpy=True)._value, b.getVelocities(asNumpy=True)._value)
                meta = json.loads((self.root/name/'run.json').read_text())
                self.assertEqual(meta['checkpoint_reload'], 'PASS')
                self.assertAlmostEqual(meta['time_ps'], .016)
                self.assertEqual(meta['steps_completed'], 20)
                self.assertEqual(meta['pilot_screen'], 'PASS')
                self.assertEqual(load_prepared(self.root/name)[-1]['stage'], 'wet_endpoint')
                self.assertEqual([m['stage'] for _,m in self.mod.verify_segments(self.root/name)],
                                 ['START', 'START', 'RELEASE', 'FREE', 'FREE'] if pause==3 else
                                 ['START', 'RELEASE', 'FREE', 'FREE'])
                old = digest(self.root/name/'manifest.json')
                self.run_protocol(name, resume=True)
                self.assertEqual(digest(self.root/name/'manifest.json'), old)

    def test_parent_velocity_time_and_admission(self):
        self.run_protocol()
        self.mod.run_protocol(self.root/'pilot', self.root/'equil', tiny_protocol('equilibration'),
                              platform='Reference', stop_after_steps=1)
        initial = mm.XmlSerializer.deserialize((self.root/'equil/initial/state.xml').read_text())
        parent = mm.XmlSerializer.deserialize((self.root/'pilot/state.xml').read_text())
        np.testing.assert_array_equal(initial.getVelocities(asNumpy=True)._value, parent.getVelocities(asNumpy=True)._value)
        self.assertAlmostEqual(initial.getTime().value_in_unit(unit.picosecond), .016)
        self.mod.run_protocol(self.root/'pilot', self.root/'equil', tiny_protocol('equilibration'),
                              platform='Reference', resume=True)
        self.assertAlmostEqual(json.loads((self.root/'equil/run.json').read_text())['time_ps'], .032)
        wrong = tiny_protocol('equilibration'); wrong['parent_admission']['duration_ps'] = 200
        with self.assertRaisesRegex(ValueError, 'duration'):
            self.mod.run_protocol(self.root/'pilot', self.root/'bad', wrong, platform='Reference')
        self.assertFalse((self.root/'bad').exists())

    def test_invalid_selection_config_and_platform_fail_without_output(self):
        for mutate in (
            lambda c: c['restraints'].update(AXQ=['NO_ATOM']),
            lambda c: c['restraints'].update(NOT_SPECIES=['C1']),
            lambda c: c['stages'][0].update(dt_ps=.0007),
            lambda c: c['seeds'].update(thermostat=0),
            lambda c: c.update(unrecognized=True),
        ):
            config=tiny_protocol(); mutate(config)
            with self.assertRaises(ValueError): self.run_protocol('bad', config)
            self.assertFalse((self.root/'bad').exists())
        with self.assertRaises(ValueError):
            self.mod.run_protocol(self.root/'prepared', self.root/'bad', tiny_protocol(), platform='NotAPlatform')
        with self.assertRaises(ValueError):
            self.run_protocol('bad', platform_properties={'NoProperty': '1'})

    def test_corrupt_segments_and_changed_identity_are_rejected(self):
        self.run_protocol(stop_after_steps=3)
        config=tiny_protocol(); config['seeds']['thermostat'] += 1
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.run_protocol(config=config, resume=True)
        checkpoint=next((self.root/'pilot').glob('segment-*/checkpoint.chk'))
        checkpoint.write_bytes(checkpoint.read_bytes()+b'bad')
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.run_protocol(resume=True)

    def test_preflight_has_no_output_and_final_probe_does_not_extend_endpoint(self):
        result=self.run_protocol(check_only=True)
        self.assertEqual(result['status'], 'preflight_pass')
        self.assertFalse((self.root/'pilot').exists())
        self.run_protocol()
        final=mm.XmlSerializer.deserialize((self.root/'pilot/state.xml').read_text())
        self.assertEqual(final.getStepCount(),20)
        self.assertAlmostEqual(final.getTime().value_in_unit(unit.picosecond),.016)
        report=json.loads((self.root/'pilot/run.json').read_text())
        self.assertEqual(report['probe_steps'],1)
        rows=[json.loads(p.read_text()) for p in (self.root/'pilot/snapshots').glob('*/metadata.json')]
        self.assertAlmostEqual(max(row['time_ps'] for row in rows),.016)


class ProtocolFailureAndParityTests(ProtocolCase):
    def test_nvt_native_resume_matches_uninterrupted_same_engine(self):
        config=tiny_protocol()
        for stage in config['stages']: stage['barostat_frequency']=0
        self.run_protocol('continuous',config)
        self.run_protocol('interrupted',config,stop_after_steps=11)
        self.run_protocol('interrupted',config,resume=True)
        for filename in ('positions.npy', 'velocities.npy'):
            np.testing.assert_array_equal(np.load(self.root/'continuous'/filename),
                                          np.load(self.root/'interrupted'/filename))

    def test_low_disk_and_wall_time_pause_have_restartable_initial_state(self):
        from unittest.mock import patch
        from collections import namedtuple
        usage = namedtuple('Usage', 'total used free')(1000, 999, 1)
        with patch('wet_simulation.protocol.shutil.disk_usage', return_value=usage):
            with self.assertRaisesRegex(OSError,'disk space'):
                self.run_protocol('disk')
            self.assertFalse((self.root/'disk').exists())
        self.run_protocol('disk',stop_after_steps=1)
        with patch('wet_simulation.protocol.shutil.disk_usage', return_value=usage):
            result = self.run_protocol('disk',resume=True)
        self.assertEqual((result['status'],result['pause_reason'],result['steps_completed']),
                         ('paused','low_disk_space',1))
        self.run_protocol('disk',resume=True)
        result = self.run_protocol('time',max_wall_seconds=1e-12)
        self.assertEqual((result['status'],result['pause_reason'],result['steps_completed']),
                         ('paused','wall_time',0))
        self.run_protocol('time',resume=True)

    def test_output_lock_prevents_concurrent_resume(self):
        import fcntl
        self.run_protocol(stop_after_steps=1)
        with (self.root/'pilot/.running.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError): self.run_protocol(resume=True)

    def test_metadata_time_corruption_and_truncated_history_are_rejected(self):
        self.run_protocol(stop_after_steps=11)
        segments=sorted((self.root/'pilot').glob('segment-*'))
        shutil.rmtree(segments[-1])
        with self.assertRaisesRegex(ValueError,'shorter'):
            self.run_protocol(resume=True)

    def test_portable_branch_requires_new_lineage_and_new_seeds(self):
        self.run_protocol()
        config=tiny_protocol('equilibration')
        with self.assertRaisesRegex(ValueError,'new lineage'):
            self.mod.run_protocol(self.root/'pilot',self.root/'branch',config,platform='Reference',
                                  branch_lineage_id='lineage-two')
        with self.assertRaisesRegex(ValueError,'new.*seed'):
            self.mod.run_protocol(self.root/'pilot',self.root/'branch',config,platform='Reference',
                                  branch_lineage_id='new-lineage')
        config['seeds']={'velocities':91,'thermostat':92,'barostat':93}
        result=self.mod.run_protocol(self.root/'pilot',self.root/'branch',config,platform='Reference',
                                     branch_lineage_id='new-lineage')
        self.assertEqual(result['lineage_id'],'new-lineage')
        self.assertEqual(result['continuation_mode'],'portable_state_new_lineage')
        self.assertFalse(result['native_checkpoint_equivalence'])
        self.assertEqual(load_prepared(self.root/'branch')[0]['lineage_id'],'new-lineage')

    def test_failed_pilot_screen_is_not_admitted(self):
        config=tiny_protocol();config['screen']['temperature_tolerance_K']=1e-15
        result=self.run_protocol(config=config)
        self.assertEqual(result['pilot_screen'],'REVIEW_REQUIRED')
        with self.assertRaisesRegex(ValueError,'screen'):
            self.mod.run_protocol(self.root/'pilot',self.root/'equil',tiny_protocol('equilibration'),platform='Reference')

    def test_sigterm_commits_state_and_resume_completes(self):
        import os
        import signal
        import subprocess
        import sys
        import time
        config=tiny_protocol()
        config['stages'][0]['duration_ps']=.5
        (self.root/'protocol.json').write_text(json.dumps(config))
        code = '''import signal
from pathlib import Path
from wet_simulation.protocol import run_protocol
result=run_protocol(*__import__('sys').argv[1:3],__import__('sys').argv[3],platform='Reference')
raise SystemExit(124 if result['status']=='paused' else 0)
'''
        command=[sys.executable,'-c',code,str(self.root/'prepared'),str(self.root/'signal'),str(self.root/'protocol.json')]
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        deadline=time.monotonic()+15
        while not (self.root/'signal/initial/metadata.json').exists() and process.poll() is None and time.monotonic()<deadline:
            time.sleep(.005)
        process.send_signal(signal.SIGTERM)
        out,err=process.communicate(timeout=20)
        self.assertEqual(process.returncode,124,out+err)
        self.assertEqual(json.loads((self.root/'signal/run.json').read_text())['pause_reason'],'signal')
        self.mod.run_protocol(self.root/'prepared',self.root/'signal',config,platform='Reference',resume=True)

    def test_checkpoint_and_rehashed_portable_state_must_agree(self):
        from workflow_config import write_json
        self.run_protocol(stop_after_steps=3)
        segment=next((self.root/'pilot').glob('segment-*'))
        path=segment/'state.xml'
        # Change one velocity in XML, then update file hashes to exercise semantic checking.
        import xml.etree.ElementTree as ET
        tree=ET.fromstring(path.read_text())
        velocity=tree.find('Velocities')[0]
        velocity.set('x',str(float(velocity.get('x'))+.1))
        path.write_text(ET.tostring(tree,encoding='unicode'))
        metadata=json.loads((segment/'metadata.json').read_text())
        metadata['hashes']['state.xml']=digest(path)
        write_json(segment/'metadata.json',metadata)
        progress=json.loads((self.root/'pilot/progress.json').read_text())
        progress['last_metadata_sha256']=digest(segment/'metadata.json')
        write_json(self.root/'pilot/progress.json',progress)
        with self.assertRaisesRegex(ValueError,'portable state'):
            self.run_protocol(resume=True)

    def test_parent_phase_anchors_use_final_positions_and_seeds(self):
        self.run_protocol()
        config=tiny_protocol('equilibration')
        config['seeds']={'velocities':51,'thermostat':52,'barostat':53}
        self.mod.run_protocol(self.root/'pilot',self.root/'equil',config,platform='Reference',stop_after_steps=1)
        system=mm.XmlSerializer.deserialize((self.root/'equil/runtime-system.xml').read_text())
        restraint=next(f for f in system.getForces() if isinstance(f,mm.CustomExternalForce))
        barostat=next(f for f in system.getForces() if isinstance(f,mm.MonteCarloBarostat))
        parent=np.load(self.root/'pilot/positions.npy')
        self.assertEqual(restraint.getNumParticles(),4)
        for number,index in enumerate([0,1,4,5]):
            selected,anchor=restraint.getParticleParameters(number)
            self.assertEqual(selected,index)
            np.testing.assert_array_equal(anchor,parent[index])
        self.assertEqual(barostat.getRandomNumberSeed(),53)
        integrator=mm.XmlSerializer.deserialize((self.root/'equil/integrator.xml').read_text())
        self.assertEqual(integrator.getRandomNumberSeed(),52)

    def test_equilibration_partial_stage_and_boundary_resume(self):
        self.run_protocol()
        config=tiny_protocol('equilibration')
        for pause in (3,8,11):
            name=f'equil-{pause}'
            result=self.mod.run_protocol(self.root/'pilot',self.root/name,config,platform='Reference',stop_after_steps=pause)
            self.assertEqual(result['steps_completed'],pause)
            result=self.mod.run_protocol(self.root/'pilot',self.root/name,config,platform='Reference',resume=True)
            self.assertEqual(result['status'],'completed')
            self.assertAlmostEqual(result['time_ps'],.032)

if __name__ == '__main__': unittest.main()
