"""Explicit staged wet protocols with immutable, native-checkpoint continuation.

Prepared molecular forces remain separate from the runtime barostat/restraints.
A portable branch always names a new lineage and uses explicit protocol seeds.
"""
import argparse
import copy
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform as host
import shutil
import signal
import struct
import sys
import time
import uuid

import numpy as np
import openmm as mm
from openmm import app, unit

from workflow_config import sample_identity, write_json
from .prepare import digest, load_prepared, write_bundle
from .run import _integer, _state, _snapshot


def _number(value, name, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f'{name} must be finite and {"nonnegative" if zero else "positive"}')


def _keys(value, required, optional=()):
    if not isinstance(value, dict) or set(value) - set(required) - set(optional) or set(required) - set(value):
        raise ValueError(f'invalid configuration fields; required: {sorted(required)}')


def _steps(duration, dt):
    count = duration / dt
    if not math.isclose(count, round(count), rel_tol=0, abs_tol=1e-7) or round(count) < 1:
        raise ValueError('duration and output intervals must be integer multiples of stage dt_ps')
    return round(count)


def load_protocol(value):
    """Validate explicit scientific settings; no sample, solvent, or duration defaults."""
    config = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else copy.deepcopy(value)
    _keys(config, ('schema_version', 'kind', 'stages', 'seeds', 'restraints', 'check_interval_ps',
                   'coordinate_interval_ps', 'checkpoint_interval_ps'), ('minimization', 'screen', 'parent_admission'))
    if type(config['schema_version']) is not int or config['schema_version'] != 1 or config['kind'] not in ('pilot', 'equilibration'):
        raise ValueError('unsupported wet protocol schema or kind')
    _keys(config['seeds'], ('velocities', 'thermostat', 'barostat'))
    for key, value in config['seeds'].items():
        _integer(value, f'seeds.{key}')
        if value > 2147483647:
            raise ValueError('seed exceeds signed 32-bit range')
    if not isinstance(config['restraints'], dict):
        raise ValueError('restraints must map species names to atom-name lists')
    for species, names in config['restraints'].items():
        if not isinstance(species, str) or not species or not isinstance(names, list) or not names:
            raise ValueError('restraint selections must be nonempty species atom-name lists')
        if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError('invalid or duplicate restraint atom names')
    intervals = ['check_interval_ps', 'coordinate_interval_ps', 'checkpoint_interval_ps']
    for key in intervals:
        _number(config[key], key)
    if not isinstance(config['stages'], list) or not config['stages']:
        raise ValueError('stages must be nonempty')
    names = []
    for stage in config['stages']:
        _keys(stage, ('name', 'duration_ps', 'dt_ps', 'restraint_k', 'barostat_frequency'))
        if not isinstance(stage['name'], str) or not stage['name'] or stage['name'] in names:
            raise ValueError('stage names must be nonempty and unique')
        names.append(stage['name'])
        for key in ('duration_ps', 'dt_ps'):
            _number(stage[key], key)
        _number(stage['restraint_k'], 'restraint_k', zero=True)
        _integer(stage['barostat_frequency'], 'barostat_frequency', 0)
        _steps(stage['duration_ps'], stage['dt_ps'])
        for key in intervals:
            _steps(config[key], stage['dt_ps'])
        if stage['restraint_k'] > 0 and not config['restraints']:
            raise ValueError('nonzero restraint requires explicit atom selections')
    if config['kind'] == 'pilot':
        if 'parent_admission' in config:
            raise ValueError('pilot cannot have parent_admission')
        _keys(config.get('minimization'), ('tolerance_kj_mol_nm', 'max_iterations'))
        _number(config['minimization']['tolerance_kj_mol_nm'], 'minimization tolerance')
        _integer(config['minimization']['max_iterations'], 'minimization iterations')
        _keys(config.get('screen'), ('stage', 'temperature_tolerance_K', 'density_relative_tolerance', 'min_samples'))
        screen = config['screen']
        if screen['stage'] not in names or config['stages'][names.index(screen['stage'])]['restraint_k'] != 0:
            raise ValueError('screen stage must identify an unrestrained stage')
        for key in ('temperature_tolerance_K', 'density_relative_tolerance'):
            _number(screen[key], key)
        _integer(screen['min_samples'], 'min_samples', 2)
    else:
        if 'minimization' in config or 'screen' in config:
            raise ValueError('equilibration inherits velocities and does not minimize or rerun the pilot screen')
        _keys(config.get('parent_admission'), ('duration_ps', 'require_pilot_screen'))
        _number(config['parent_admission']['duration_ps'], 'parent duration')
        if type(config['parent_admission']['require_pilot_screen']) is not bool:
            raise ValueError('require_pilot_screen must be boolean')
    return config


def _selection(config, sample, topology):
    available = {s['name']: s for s in sample['species']}
    selected = []
    for species, names in config['restraints'].items():
        if species not in available or available[species]['count'] == 0:
            raise ValueError(f'restraint species missing or has zero count: {species}')
        residues = [r for r in topology.residues() if r.name == species]
        for residue in residues:
            atoms = {a.name: a.index for a in residue.atoms()}
            if set(names) - set(atoms):
                raise ValueError(f'restraint atom selection absent from species {species}')
            selected.extend(atoms[name] for name in names)
    return sorted(selected)


def _stage_at(config, done):
    start = 0
    for index, stage in enumerate(config['stages']):
        end = start + _steps(stage['duration_ps'], stage['dt_ps'])
        if done < end:
            return index, start, end, stage
        start = end
    return None


def _time_at(config, done):
    result = 0.
    for stage in config['stages']:
        count = min(done, _steps(stage['duration_ps'], stage['dt_ps']))
        result += count * stage['dt_ps']
        done -= count
        if not done:
            return result
    raise ValueError('steps exceed protocol schedule')


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_tree(pending):
    for path in pending.rglob('*'):
        if path.is_file():
            with path.open('rb') as handle:
                os.fsync(handle.fileno())
    for path in sorted((p for p in pending.rglob('*') if p.is_dir()), reverse=True):
        _fsync_directory(path)
    _fsync_directory(pending)


def _commit(pending, destination):
    _sync_tree(pending)
    pending.rename(destination)
    _fsync_directory(destination.parent)


def _verify_files(folder, metadata):
    hashes = metadata.get('hashes', {})
    required = {'checkpoint.chk', 'state.xml'}
    if not required.issubset(hashes):
        raise ValueError('incomplete checkpoint hashes')
    actual = {str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p.name != 'metadata.json'}
    # Snapshot metadata belongs to the commit too.
    actual |= {str(p.relative_to(folder)) for p in folder.glob('snapshots/*/metadata.json')}
    if actual != set(hashes):
        raise ValueError('committed file inventory differs from hashes')
    for name, expected in hashes.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or digest(path) != expected:
            raise ValueError(f'committed file hash mismatch: {name}')


def verify_segments(output):
    """Verify the entire contiguous, hash-chained history before native loading."""
    output = Path(output)
    identity = json.loads((output/'identity.json').read_text())
    config = load_protocol(identity['protocol'])
    initial = json.loads((output/'initial/metadata.json').read_text())
    _verify_files(output/'initial', initial)
    previous_hash = digest(output/'initial/metadata.json')
    if initial['identity_sha256'] != _json_hash(identity) or initial['end_step'] != 0:
        raise ValueError('initial checkpoint identity mismatch')
    entries = []
    done = 0
    for index, folder in enumerate(sorted(output.glob('segment-*')), 1):
        metadata = json.loads((folder/'metadata.json').read_text())
        if folder.name != f'segment-{index:06d}' or metadata['start_step'] != done or metadata['end_step'] <= done:
            raise ValueError('noncontiguous committed segments')
        active = _stage_at(config, done)
        if active is None or metadata['end_step'] > active[2] or metadata['stage_index'] != active[0]:
            raise ValueError('segment crosses or misidentifies protocol stage')
        stage = active[3]
        if any(metadata[key] != stage[key] for key in ('dt_ps', 'restraint_k', 'barostat_frequency')) or metadata['stage'] != stage['name']:
            raise ValueError('segment settings differ from protocol')
        if metadata['previous_sha256'] != previous_hash or metadata['identity_sha256'] != _json_hash(identity):
            raise ValueError('segment metadata hash chain or identity mismatch')
        if not math.isclose(metadata['time_ps'], identity['parent_time_ps'] + _time_at(config, metadata['end_step']), abs_tol=1e-4, rel_tol=0):
            raise ValueError('segment time differs from schedule')
        if not {'trajectory.dcd', 'state.csv'}.issubset(metadata['hashes']):
            raise ValueError('incomplete segment trajectory/state files')
        _verify_files(folder, metadata)
        with (folder/'trajectory.dcd').open('rb') as handle:
            header = handle.read(12)
        if len(header) != 12 or header[4:8] != b'CORD' or struct.unpack('<i', header[8:12])[0] != metadata['frames']:
            raise ValueError('DCD frame count mismatch')
        previous_hash = digest(folder/'metadata.json')
        done = metadata['end_step']
        entries.append((folder, metadata))
    if (output/'progress.json').exists():
        progress = json.loads((output/'progress.json').read_text())
        if progress['segments'] > len(entries) or progress['steps_completed'] > done:
            raise ValueError('committed history is shorter than durable progress')
        expected = digest(entries[progress['segments']-1][0]/'metadata.json') if progress['segments'] else digest(output/'initial/metadata.json')
        if progress['last_metadata_sha256'] != expected:
            raise ValueError('durable progress metadata hash mismatch')
    return entries


def storage_required(atoms, remaining_steps, checkpoint_steps, coordinate_steps, reserve_bytes=1024**3):
    """Conservative uncompressed estimate for checkpoints, XML, DCD, and snapshots."""
    segments = math.ceil(remaining_steps/checkpoint_steps)
    frames = math.ceil(remaining_steps/coordinate_steps)
    return math.ceil(1.2*(segments*(600*atoms+200000)+frames*(48*atoms+5000)+1200*atoms)) + reserve_bytes


def _make_simulation(system, top, anchors, indices, config, wet, engine_platform, properties, frequency=None, dt=None):
    runtime = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    first = config['stages'][0]
    barostat = mm.MonteCarloBarostat(wet['pressure_bar']*unit.bar, wet['temperature_K']*unit.kelvin,
                                    first['barostat_frequency'] if frequency is None else frequency)
    barostat.setRandomNumberSeed(config['seeds']['barostat'])
    runtime.addForce(barostat)
    restraint = mm.CustomExternalForce('0.5*k*periodicdistance(x,y,z,x0,y0,z0)^2')
    restraint.addGlobalParameter('k', first['restraint_k'])
    for name in ('x0', 'y0', 'z0'):
        restraint.addPerParticleParameter(name)
    for index in indices:
        restraint.addParticle(index, anchors[index])
    runtime.addForce(restraint)
    integrator = mm.LangevinMiddleIntegrator(wet['temperature_K']*unit.kelvin, wet['friction_per_ps']/unit.picosecond,
                                            (first['dt_ps'] if dt is None else dt)*unit.picosecond)
    integrator.setConstraintTolerance(wet['constraint_tolerance'])
    integrator.setRandomNumberSeed(config['seeds']['thermostat'])
    sim = app.Simulation(top, runtime, integrator, engine_platform, properties)
    return sim, runtime, barostat


def _check_loaded(sim, metadata, config, parent_time, state_path, tolerance=(.1, 1e-7)):
    state, xyz, velocities, box, energy = _state(sim.context)
    saved = mm.XmlSerializer.deserialize(Path(state_path).read_text())
    for actual, expected in ((xyz, saved.getPositions(asNumpy=True).value_in_unit(unit.nanometer)),
                             (velocities, saved.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)),
                             (box, saved.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))):
        if not np.allclose(actual, expected, rtol=0, atol=1e-10):
            raise ValueError('native checkpoint differs from committed portable state coordinates, velocities, or box')
    if saved.getStepCount() != metadata['end_step'] or abs(saved.getTime().value_in_unit(unit.picosecond)-metadata['time_ps']) > 1e-7:
        raise ValueError('committed portable state time or step mismatch')
    if sim.currentStep != metadata['end_step'] or abs(state.getTime().value_in_unit(unit.picosecond) -
            (parent_time+_time_at(config, metadata['end_step']))) > 1e-4:
        raise ValueError('native restart time or step mismatch')
    if abs(energy-metadata['energy_kj_mol']) > max(tolerance[0], abs(energy)*tolerance[1]):
        raise ValueError('native restart energy mismatch')
    if abs(sim.context.getParameter('k')-metadata['restraint_k']) > 1e-10:
        raise ValueError('native restart restraint mismatch')
    if abs(sim.integrator.getStepSize().value_in_unit(unit.picosecond)-metadata['dt_ps']) > 1e-12:
        raise ValueError('native restart timestep mismatch')
    return state, xyz, velocities, box, energy


def _save_state(folder, sim, metadata):
    sim.saveCheckpoint(str(folder/'checkpoint.chk'))
    sim.saveState(str(folder/'state.xml'))
    metadata['hashes'] = {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}
    write_json(folder/'metadata.json', metadata)


def _screen(output, config, temperature):
    rows = []
    screen = config.get('screen')
    target = screen['stage'] if screen else config['stages'][-1]['name']
    for folder in sorted(output.glob('segment-*')):
        with (folder/'state.csv').open() as handle:
            rows.extend(row for row in csv.DictReader(handle) if row['stage'] == target)
    temps = [float(row['temperature_K']) for row in rows]
    densities = [float(row['density_g_ml']) for row in rows]
    if not rows:
        return {'pilot_screen': 'REVIEW_REQUIRED'} if screen else {}
    mid = max(1, len(rows)//2)
    first = float(np.mean(densities[:mid])); second = float(np.mean(densities[mid:] or densities))
    result = {'free_mean_temperature_K': float(np.mean(temps)), 'free_density_first_half_g_ml': first,
              'free_density_second_half_g_ml': second}
    if screen:
        result['pilot_screen'] = 'PASS' if (len(rows) >= screen['min_samples'] and
            abs(result['free_mean_temperature_K']-temperature) <= screen['temperature_tolerance_K'] and
            abs(second/first-1) <= screen['density_relative_tolerance']) else 'REVIEW_REQUIRED'
    return result


def run_protocol(input_bundle, output_dir, protocol, *, resume=False, platform='CPU', platform_properties=None,
                 threads=1, max_wall_seconds=300., stop_after_steps=None, check_only=False,
                 branch_lineage_id=None, min_free_bytes=1024**3):
    """Run/pause/resume one explicit phase. Native incompatibility never falls back."""
    config = load_protocol(protocol)
    _integer(threads, 'threads'); _number(max_wall_seconds, 'max_wall_seconds')
    _integer(min_free_bytes, 'min_free_bytes', 0)
    if stop_after_steps is not None:
        _integer(stop_after_steps, 'stop_after_steps')
    source, output = Path(input_bundle).resolve(), Path(output_dir).resolve()
    sample, system, top, xyz, manifest = load_prepared(source)
    indices = _selection(config, sample, top)
    wet = sample['wet']
    parent_state = None
    parent_time = 0.
    if config['kind'] == 'pilot':
        if manifest['stage'] != 'wet_prepared' or branch_lineage_id is not None:
            raise ValueError('pilot requires wet_prepared input; portable branches require equilibration')
    else:
        if manifest['stage'] != 'wet_endpoint':
            raise ValueError('equilibration requires a completed pilot endpoint')
        parent = json.loads((source/'run.json').read_text())
        required = {'state.xml', 'velocities.npy', 'run.json', 'checkpoint.chk'}
        if not required.issubset(manifest['hashes']):
            raise ValueError('parent state, checkpoint, or report is not bound by endpoint hashes')
        if parent.get('status') != 'completed' or parent.get('checkpoint_reload') != 'PASS':
            raise ValueError('parent did not complete its checkpoint probe')
        admission = config['parent_admission']
        if parent.get('protocol_kind') != 'pilot' and branch_lineage_id is None:
            raise ValueError('new equilibration requires a pilot; another endpoint requires explicit portable branch')
        if not math.isclose(parent['duration_completed_ps'], admission['duration_ps'], rel_tol=0, abs_tol=1e-6):
            raise ValueError('parent duration differs from admission requirement')
        if admission['require_pilot_screen'] and parent.get('pilot_screen') != 'PASS':
            raise ValueError('parent pilot screen did not pass')
        parent_state = mm.XmlSerializer.deserialize((source/'state.xml').read_text())
        parent_time = parent_state.getTime().value_in_unit(unit.picosecond)
        if not math.isclose(parent_time, parent['time_ps'], rel_tol=0, abs_tol=1e-6):
            raise ValueError('parent state/report time mismatch')
        np.testing.assert_allclose(parent_state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), xyz, rtol=0, atol=1e-10)
        np.testing.assert_allclose(parent_state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond),
                                   np.load(source/'velocities.npy', allow_pickle=False), rtol=0, atol=1e-10)
    if branch_lineage_id is not None:
        if not isinstance(branch_lineage_id, str) or not branch_lineage_id.strip() or branch_lineage_id == sample['lineage_id']:
            raise ValueError('portable branch requires an explicit new lineage ID')
        parent_seeds = parent.get('identity', {}).get('protocol', {}).get('seeds', {})
        if any(config['seeds'][key] == parent_seeds.get(key) for key in ('thermostat', 'barostat')):
            raise ValueError('portable branch requires new thermostat and barostat seeds')
        sample = dict(sample, lineage_id=branch_lineage_id)
    try:
        engine = mm.Platform.getPlatformByName(platform)
    except Exception as exc:
        raise ValueError(f'unavailable OpenMM platform: {platform}') from exc
    # The historical GPU runs used mixed precision; OpenMM's default is different.
    properties = ({'Threads': str(threads)} if platform == 'CPU' else
                  {'Precision': 'mixed', 'DeviceIndex': '0'} if platform == 'CUDA' else {})
    if platform_properties is not None:
        if not isinstance(platform_properties, dict) or any(not isinstance(v, str) for v in platform_properties.values()):
            raise ValueError('platform_properties must contain string values')
        properties.update(platform_properties)
    if set(properties) - set(engine.getPropertyNames()):
        raise ValueError('unsupported platform property')
    sim, runtime, barostat = _make_simulation(system, top, xyz, indices, config, wet, engine, properties)
    initial_system_xml = mm.XmlSerializer.serialize(runtime)
    initial_integrator_xml = mm.XmlSerializer.serialize(sim.integrator)
    identity = {'protocol': config, 'sample_identity': sample_identity(sample),
                'input_manifest_sha256': digest(source/'manifest.json'),
                'parent_time_ps': parent_time, 'parent_lineage_id': manifest['lineage_id'],
                'branch_lineage_id': branch_lineage_id, 'engine_version': mm.__version__,
                'platform': platform, 'platform_properties': {key: engine.getPropertyValue(sim.context, key) for key in engine.getPropertyNames()},
                'runtime_system_sha256': hashlib.sha256(initial_system_xml.encode()).hexdigest(),
                'integrator_sha256': hashlib.sha256(initial_integrator_xml.encode()).hexdigest(),
                'runtime': {'python': sys.version, 'system': host.system(), 'release': host.release(), 'machine': host.machine(), 'node': host.node()},
                'code_sha256': {p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name('prepare.py'),
                    Path(__file__).with_name('run.py'), Path(__file__).parents[1]/'workflow_config.py']}}
    total = sum(_steps(s['duration_ps'], s['dt_ps']) for s in config['stages'])
    lock = None
    previous_handlers = {}
    stopped = [False]
    started = time.monotonic()
    entries = []
    metadata = None
    record = None
    try:
        if resume:
            if not output.is_dir():
                raise ValueError('native resume output does not exist')
            lock = (output/'.running.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if json.loads((output/'identity.json').read_text()) != identity:
                raise ValueError('native resume identity changed (inputs, protocol, platform, runtime, or code)')
            if digest(output/'runtime-system.xml') != identity['runtime_system_sha256'] or digest(output/'integrator.xml') != identity['integrator_sha256']:
                raise ValueError('runtime system or integrator hash mismatch')
            entries = verify_segments(output)
            folder, metadata = entries[-1] if entries else (output/'initial', json.loads((output/'initial/metadata.json').read_text()))
            if (output/'manifest.json').exists():
                load_prepared(output)
                result = json.loads((output/'run.json').read_text())
                if result['status'] != 'completed' or metadata['end_step'] != total:
                    raise ValueError('endpoint completion disagrees with committed history')
                return result
            del sim
            sim, runtime, barostat = _make_simulation(system, top, xyz, indices, config, wet, engine, properties,
                                                     metadata['barostat_frequency'], metadata['dt_ps'])
            sim.loadCheckpoint(str(folder/'checkpoint.chk'))
            _check_loaded(sim, metadata, config, parent_time, folder/'state.xml')
        else:
            if output.exists():
                raise FileExistsError(output)
            sim.context.setPositions(xyz*unit.nanometer)
            if parent_state is not None:
                sim.context.setState(parent_state)
                sim.context.setStepCount(0)
                sim.context.setParameter('k', config['stages'][0]['restraint_k'])
                before = parent_state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)
                after = sim.context.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)
                if not np.allclose(before, after, atol=1e-10, rtol=0):
                    raise ValueError('parent velocities were not preserved')
            else:
                sim.context.applyConstraints(wet['constraint_tolerance'])
        remaining = total-(metadata['end_step'] if metadata else 0)
        projected = min_free_bytes
        remaining_done = metadata['end_step'] if metadata else 0
        while remaining_done < total:
            _, _, stage_end, stage = _stage_at(config, remaining_done)
            projected += storage_required(system.getNumParticles(), stage_end-remaining_done,
                _steps(config['checkpoint_interval_ps'], stage['dt_ps']),
                _steps(config['coordinate_interval_ps'], stage['dt_ps']), 0)
            remaining_done = stage_end
        disk_path = output
        while not disk_path.exists():
            disk_path = disk_path.parent
        admission_low_disk = remaining > 0 and shutil.disk_usage(disk_path).free < projected
        if admission_low_disk and (not resume or check_only):
            raise OSError(f'insufficient disk space for remaining protocol: {projected} bytes required')
        if check_only:
            _state(sim.context)
            return {'status': 'preflight_pass', 'steps_completed': metadata['end_step'] if metadata else 0,
                    'steps_requested': total, 'identity': identity}
        if not resume:
            output.mkdir(parents=True, exist_ok=False)
            lock = (output/'.running.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            write_json(output/'identity.json', identity)
            (output/'runtime-system.xml').write_text(initial_system_xml)
            (output/'integrator.xml').write_text(initial_integrator_xml)
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, lambda signum, frame: stopped.__setitem__(0, True))
        minimized_force = metadata.get('minimized_max_force_kj_mol_nm') if metadata else None
        if metadata is None:
            if parent_state is None:
                minimization = config['minimization']
                sim.minimizeEnergy(tolerance=minimization['tolerance_kj_mol_nm']*unit.kilojoule_per_mole/unit.nanometer,
                                   maxIterations=minimization['max_iterations'])
                forces = sim.context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
                if not np.isfinite(forces).all():
                    raise ValueError('nonfinite minimized forces')
                minimized_force = float(np.max(np.linalg.norm(forces, axis=1)))
                sim.context.setVelocitiesToTemperature(wet['temperature_K']*unit.kelvin, config['seeds']['velocities'])
                sim.context.applyVelocityConstraints(wet['constraint_tolerance'])
            state, positions, velocities, box, energy = _state(sim.context)
            first = config['stages'][0]
            metadata = {'end_step': 0, 'stage_index': -1, 'time_ps': parent_time, 'energy_kj_mol': energy,
                        'restraint_k': first['restraint_k'], 'barostat_frequency': first['barostat_frequency'],
                        'dt_ps': first['dt_ps'], 'minimized_max_force_kj_mol_nm': minimized_force,
                        'identity_sha256': _json_hash(identity)}
            pending = output/('.initial-'+uuid.uuid4().hex); pending.mkdir()
            _snapshot(pending, sample, identity, 0, state, positions, box)
            _save_state(pending, sim, metadata)
            _commit(pending, output/'initial')
            write_json(output/'progress.json', {'segments': 0, 'steps_completed': 0,
                                                 'last_metadata_sha256': digest(output/'initial/metadata.json')})
        done = metadata['end_step']
        active_index = metadata['stage_index']
        masses = sum(system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles()))
        dof = 3*system.getNumParticles()-system.getNumConstraints()-3
        if dof <= 0:
            raise ValueError('nonpositive kinetic temperature degrees of freedom')
        record = {'status': 'running', 'protocol_kind': config['kind'], 'sample_id': sample['sample_id'],
                  'lineage_id': sample['lineage_id'], 'identity': identity, 'steps_requested': total,
                  'steps_completed': done, 'parent_time_ps': parent_time,
                  'duration_requested_ps': sum(s['duration_ps'] for s in config['stages']),
                  'minimized_max_force_kj_mol_nm': minimized_force,
                  'continuation_mode': 'portable_state_new_lineage' if branch_lineage_id else ('parent_state_phase_transfer' if parent_state else 'fresh'),
                  'native_checkpoint_equivalence': False if branch_lineage_id else None,
                  'bitwise_uninterrupted_trajectory_equivalence': 'NOT_GUARANTEED',
                  'projected_remaining_storage_bytes': projected,
                  'scientific_convergence': 'NOT_ESTABLISHED'}
        write_json(output/'run.json', record)
        attempted = 0
        pause_reason = None
        def pause():
            if admission_low_disk: return 'low_disk_space'
            if stopped[0]: return 'signal'
            if time.monotonic()-started >= max_wall_seconds: return 'wall_time'
            if stop_after_steps is not None and attempted >= stop_after_steps: return 'step_bound'
            return None
        while done < total:
            pause_reason = pause()
            if pause_reason:
                break
            index, stage_start, end, stage = _stage_at(config, done)
            dt = stage['dt_ps']
            checkpoint_steps = _steps(config['checkpoint_interval_ps'], dt)
            coordinate_steps = _steps(config['coordinate_interval_ps'], dt)
            check_steps = _steps(config['check_interval_ps'], dt)
            need = storage_required(system.getNumParticles(), min(checkpoint_steps, end-done), checkpoint_steps, coordinate_steps, min_free_bytes)
            if shutil.disk_usage(output).free < need:
                pause_reason = 'low_disk_space'; break
            if index != active_index:
                if config['kind'] == 'pilot' or barostat.getFrequency() != stage['barostat_frequency']:
                    barostat.setFrequency(stage['barostat_frequency'])
                    sim.context.reinitialize(preserveState=True)
                sim.integrator.setStepSize(dt*unit.picosecond)
                sim.context.setParameter('k', stage['restraint_k'])
                active_index = index
            begin = done
            stop = min(end, done+checkpoint_steps)
            pending = output/('.pending-'+uuid.uuid4().hex); pending.mkdir()
            frames = 0
            with (pending/'trajectory.dcd').open('wb') as trajectory, (pending/'state.csv').open('w', newline='') as table:
                writer = csv.writer(table)
                writer.writerow(['step', 'time_ps', 'stage', 'potential_kj_mol', 'temperature_K', 'density_g_ml', 'volume_nm3'])
                dcd = app.DCDFile(trajectory, top, dt*unit.picosecond,
                                  firstStep=round((parent_time+_time_at(config, stage_start))/dt)+(done-stage_start)//coordinate_steps*coordinate_steps+coordinate_steps,
                                  interval=coordinate_steps)
                while done < stop:
                    offset = done-stage_start
                    n = min(stop-done, check_steps-offset%check_steps, coordinate_steps-offset%coordinate_steps)
                    if stop_after_steps is not None:
                        n = min(n, stop_after_steps-attempted)
                    sim.step(n); done += n; attempted += n
                    state, positions, velocities, box, energy = _state(sim.context)
                    now = state.getTime().value_in_unit(unit.picosecond)
                    if abs(now-parent_time-_time_at(config, done)) > 1e-4:
                        raise ValueError('integration time differs from protocol')
                    offset = done-stage_start
                    if offset%check_steps == 0 or done == end:
                        kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
                        volume = float(np.linalg.det(box))
                        writer.writerow([done, now, stage['name'], energy, 2*kinetic/(dof*.00831446261815324),
                                         masses/(6.02214076e23*volume*1e-21), volume])
                    if offset%coordinate_steps == 0:
                        dcd.writeModel(state.getPositions(), periodicBoxVectors=state.getPeriodicBoxVectors()); frames += 1
                        _snapshot(pending, sample, identity, done, state, positions, box)
                    pause_reason = pause()
                    if pause_reason:
                        break
            metadata = {'start_step': begin, 'end_step': done, 'stage_index': index, 'stage': stage['name'],
                        'time_ps': now, 'energy_kj_mol': energy, 'restraint_k': stage['restraint_k'],
                        'barostat_frequency': stage['barostat_frequency'], 'dt_ps': dt, 'frames': frames,
                        'minimized_max_force_kj_mol_nm': minimized_force, 'identity_sha256': _json_hash(identity),
                        'previous_sha256': digest(entries[-1][0]/'metadata.json') if entries else digest(output/'initial/metadata.json')}
            _save_state(pending, sim, metadata)
            destination = output/f'segment-{len(entries)+1:06d}'
            _commit(pending, destination); entries.append((destination, metadata))
            write_json(output/'progress.json', {'segments': len(entries), 'steps_completed': done,
                                                 'last_metadata_sha256': digest(destination/'metadata.json')})
            record.update(steps_completed=done, time_ps=now, duration_completed_ps=_time_at(config, done))
            write_json(output/'run.json', record)
            if pause_reason:
                break
        record.update(steps_completed=done, time_ps=parent_time+_time_at(config, done),
                      duration_completed_ps=_time_at(config, done), elapsed_seconds_this_attempt=time.monotonic()-started)
        if done < total:
            record.update(status='paused', pause_reason=pause_reason)
            write_json(output/'run.json', record)
            return record
        state, positions, velocities, box, energy = _state(sim.context)
        last_folder = entries[-1][0]
        del sim
        probe, _, _ = _make_simulation(system, top, xyz, indices, config, wet, engine, properties,
                                       metadata['barostat_frequency'], metadata['dt_ps'])
        probe.loadCheckpoint(str(last_folder/'checkpoint.chk'))
        _check_loaded(probe, metadata, config, parent_time, last_folder/'state.xml', (.01, 1e-8) if config['kind']=='pilot' else (.1, 1e-7))
        probe.step(1); _state(probe.context)
        del probe
        record.update(status='completed', checkpoint_reload='PASS', probe_steps=1,
                      **_screen(output, config, wet['temperature_K']))
        staging = output/('.endpoint-'+uuid.uuid4().hex); staging.mkdir()
        shutil.copyfile(last_folder/'state.xml', staging/'state.xml')
        shutil.copyfile(last_folder/'checkpoint.chk', staging/'checkpoint.chk')
        np.save(staging/'velocities.npy', velocities, allow_pickle=False)
        write_json(staging/'run.json', record)
        for folder in [output/'initial'] + [p for p,_ in entries]:
            for snapshot in sorted((folder/'snapshots').glob('step-*')):
                target = staging/'snapshots'/snapshot.name
                target.mkdir(parents=True)
                for path in snapshot.iterdir():
                    os.link(path, target/path.name)
        final_snapshot = staging/'snapshots'/f'step-{done:012d}'
        if not final_snapshot.exists():
            _snapshot(staging, sample, identity, done, state, positions, box)
        system.setDefaultPeriodicBoxVectors(*(box*unit.nanometer))
        top.setPeriodicBoxVectors(box*unit.nanometer)
        endpoint_sample = dict(sample, box_nm=np.diag(box).tolist())
        write_bundle(staging, endpoint_sample, system, top, positions, manifest['molecules'],
                     {'stage': 'wet_endpoint', 'input_sample_identity': identity['sample_identity'],
                      'input_manifest_sha256': identity['input_manifest_sha256'], 'run_identity': identity})
        endpoint_manifest = json.loads((staging/'manifest.json').read_text())
        immutable = [output/'identity.json', output/'runtime-system.xml', output/'integrator.xml', output/'progress.json']
        immutable += [p for folder in [output/'initial']+[p for p,_ in entries] for p in folder.rglob('*') if p.is_file()]
        endpoint_manifest['hashes'].update({str(p.relative_to(output)): digest(p) for p in immutable})
        write_json(staging/'manifest.json', endpoint_manifest)
        _sync_tree(staging)
        for path in sorted(staging.iterdir(), key=lambda p: p.name=='manifest.json'):
            destination = output/path.name
            if destination.is_dir():
                shutil.rmtree(destination)
            os.replace(path, destination)
        staging.rmdir(); _fsync_directory(output)
        load_prepared(output)
        return record
    except Exception as exc:
        if record is not None and not (output/'manifest.json').exists():
            record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            write_json(output/'run.json', record)
        raise
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        if lock is not None:
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_bundle', type=Path); parser.add_argument('output', type=Path)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--resume', action='store_true'); parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--platform', default='CPU'); parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--platform-properties', type=json.loads)
    parser.add_argument('--max-wall-seconds', type=float, default=300.)
    parser.add_argument('--stop-after-steps', type=int); parser.add_argument('--branch-lineage-id')
    parser.add_argument('--min-free-bytes', type=int, default=1024**3)
    args = vars(parser.parse_args()); args['output_dir'] = args.pop('output')
    result = run_protocol(**args)
    print(json.dumps(result, allow_nan=False))
    return 124 if result['status']=='paused' else 0


if __name__ == '__main__':
    raise SystemExit(main())
