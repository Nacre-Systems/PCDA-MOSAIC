"""Checked native checkpoints, explicit portable branches and atomic drying commits.

The numerical methods follow archived 039–043. The archive's solvent-specific
packet layout is not a native import format; these APIs consume publication runs.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform as host_platform
import shutil
import time
import uuid

import numpy as np
import openmm as mm
from openmm import app, unit
from workflow_config import write_json, sample_identity, load_sample
from drying_simulation import mobile as m

SEGMENT_FILES = {'coordinates.npz', 'checkpoint.chk', 'system.xml', 'integrator.xml',
                 'state.xml', 'reference.npz', 'metrics.json', 'removals.json'}


def read(path):
    return json.loads(Path(path).read_text())


def digest_json(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def integrator_seed(seed):
    if type(seed) is not int or seed <= 0:
        raise ValueError('Context seed must be a positive integer')
    return (seed - 1) % 2147483647 + 1


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    return {name: m._digest(root / name) for name in
            ('drying_simulation/mobile.py', 'drying_simulation/projection.py',
             'drying_simulation/restart.py', 'workflow_config.py')}


def runtime(context):
    platform = context.getPlatform()
    properties = {name: platform.getPropertyValue(context, name) for name in platform.getPropertyNames()}
    engine = Path(mm._openmm.__file__)
    return {'engine_version': mm.__version__, 'engine_full_version': mm.version.full_version,
            'engine_binary_sha256': m._digest(engine), 'platform': platform.getName(),
            'platform_properties': properties,
            'platform_context_properties': {k: v for k, v in properties.items()
                                            if k not in {'DeviceName', 'OpenCLPlatformName'}},
            'host_system': host_platform.system(),
            'host_release': host_platform.release(), 'host_machine': host_platform.machine(),
            'host_processor': host_platform.processor()}


def _bounds(values, name):
    if (not isinstance(values, list) or len(values) != 2 or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
            or values[0] < 0 or values[0] >= values[1]):
        raise ValueError(name + ' requires finite ordered nonnegative bounds')


def initialization(sample):
    cfg = sample['drying'].get('initialization', {})
    allowed = {'velocity_mode', 'minimize_tolerance_kj_mol_nm', 'minimize_max_iterations',
               'pilot_duration_ps', 'pilot_temperature_bounds_K', 'preflight_steps'}
    if not isinstance(cfg, dict) or set(cfg) - allowed:
        raise ValueError('Unknown drying initialization field')
    cfg = dict(cfg)
    cfg.setdefault('velocity_mode', 'preserve')
    cfg.setdefault('pilot_duration_ps', 0)
    cfg.setdefault('preflight_steps', 0)
    if cfg['velocity_mode'] not in ('preserve', 'thermal'):
        raise ValueError('velocity_mode must be preserve or thermal')
    for name in ('pilot_duration_ps',):
        if type(cfg[name]) not in (int, float) or not math.isfinite(cfg[name]) or cfg[name] < 0:
            raise ValueError('Invalid initialization.' + name)
    if type(cfg['preflight_steps']) is not int or cfg['preflight_steps'] < 0:
        raise ValueError('preflight_steps must be a nonnegative integer')
    if 'minimize_tolerance_kj_mol_nm' in cfg or 'minimize_max_iterations' in cfg:
        tolerance, iterations = cfg.get('minimize_tolerance_kj_mol_nm'), cfg.get('minimize_max_iterations')
        if (type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance <= 0
                or type(iterations) is not int or iterations <= 0):
            raise ValueError('Minimization requires positive tolerance and finite iteration cap')
    if cfg['pilot_duration_ps']:
        ratio = cfg['pilot_duration_ps'] / sample['drying']['collection_interval_ps']
        if ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-7) or cfg['pilot_duration_ps'] > sample['drying']['duration_ps']:
            raise ValueError('Pilot must end on a collection boundary within duration')
        _bounds(cfg.get('pilot_temperature_bounds_K'), 'pilot_temperature_bounds_K')
    elif 'pilot_temperature_bounds_K' in cfg:
        raise ValueError('Pilot temperature bounds require a positive pilot duration')
    if 'temperature_bounds_K' in sample['drying']:
        _bounds(sample['drying']['temperature_bounds_K'], 'temperature_bounds_K')
    return cfg


def load_inputs(folder):
    folder = Path(folder).resolve()
    sample, system, top, positions, manifest = m.load_film(folder)
    initialization(sample)
    molecules = {item['molecule_id']: list(range(item['atom_start'], item['atom_start'] + item['atom_count']))
                 for item in manifest['molecules']}
    return {'folder': folder, 'sample': sample, 'top': top, 'original': positions, 'manifest': manifest,
            'source': mm.XmlSerializer.deserialize((folder / 'source-system.xml').read_text()),
            'box': np.array(sample['box_nm']), 'film': read(folder / 'film.json'), 'molecules': molecules,
            'protected': {x['molecule_id'] for x in manifest['molecules'] if x['role'] == 'solute'},
            'removable': {x['molecule_id'] for x in manifest['molecules'] if x['role'] == 'solvent'}}


def base_identity(data):
    folder, sample, manifest = data['folder'], data['sample'], data['manifest']
    return {'sample_id': sample['sample_id'], 'lineage_id': sample['lineage_id'],
            'sample_identity': manifest['sample_identity'],
            'input_manifest_sha256': m._digest(folder / 'manifest.json'),
            'configuration_sha256': m._digest(folder / 'sample.json'),
            'source_system_sha256': m._digest(folder / 'source-system.xml'),
            'code_hashes': code_hashes(), 'restart_schema_version': 1}


def check_identity(identity, data):
    for name, value in base_identity(data).items():
        if identity.get(name) != value:
            raise ValueError('Restart inputs or physical protocol changed: ' + name)


def checked_hashes(folder, hashes, required):
    if not isinstance(hashes, dict) or set(hashes) != required:
        raise ValueError('Incomplete committed segment hash manifest')
    for name, expected in hashes.items():
        if not (folder / name).is_file() or m._digest(folder / name) != expected:
            raise ValueError('Committed segment hash mismatch: ' + name)


def segment_data(path, identity, data):
    meta = read(path / 'metadata.json')
    if meta.get('identity_sha256') != digest_json(identity) or any(meta.get(k) != v for k, v in identity.items()):
        raise ValueError('Segment identity or runtime mismatch')
    checked_hashes(path, meta.get('hashes'), SEGMENT_FILES)
    with np.load(path / 'coordinates.npz', allow_pickle=False) as z:
        arrays = {name: z[name].copy() for name in z.files}
    step = meta.get('step')
    stride = m._schedule(data['sample'])['collection_interval_ps']
    if type(step) is not int or step < 0 or step % stride or step > identity['target_step']:
        raise ValueError('Invalid committed step')
    expected_time = step * data['sample']['drying']['dt_ps']
    if (not math.isclose(meta.get('time_ps', -1), expected_time, rel_tol=0, abs_tol=1e-9) or
            not math.isclose(float(arrays['time_ps']), expected_time, rel_tol=0, abs_tol=1e-9)):
        raise ValueError('Committed time mismatch')
    keep = arrays['source_atom_indices']
    if keep.ndim != 1 or not np.issubdtype(keep.dtype, np.integer) or np.any(np.diff(keep) <= 0):
        raise ValueError('Invalid original atom identity/order')
    active = m.local_map(data['molecules'], keep)
    if not data['protected'].issubset(active) or not np.array_equal(arrays['molecule_ids'], list(active)):
        raise ValueError('Retained molecule identity mismatch')
    if meta.get('solvent_remaining') != len(data['removable'].intersection(active)):
        raise ValueError('Retained solvent count mismatch')
    for name in ('positions_nm', 'velocities_nm_ps'):
        if arrays[name].shape != (len(keep), 3) or not np.isfinite(arrays[name]).all():
            raise ValueError('Invalid committed ' + name)
    if not np.allclose(arrays['box_vectors_nm'], np.diag(data['box']), rtol=0, atol=1e-10):
        raise ValueError('Committed box mismatch')
    system = m.make_system(data['source'], keep, data['box'])
    if (path / 'system.xml').read_text() != mm.XmlSerializer.serialize(system):
        raise ValueError('Reconstructed System differs from committed System')
    it = mm.XmlSerializer.deserialize((path / 'integrator.xml').read_text())
    seed = meta.get('context_seed')
    if type(seed) is not int or not 1 <= seed <= 2147483647 or it.getRandomNumberSeed() != seed:
        raise ValueError('Native construction seed mismatch')
    expected_it = mm.LangevinMiddleIntegrator(data['sample']['drying']['temperature_K'],
                                             data['sample']['drying']['friction_per_ps'],
                                             data['sample']['drying']['dt_ps'])
    expected_it.setConstraintTolerance(data['sample']['wet']['constraint_tolerance'])
    expected_it.setRandomNumberSeed(seed)
    if mm.XmlSerializer.serialize(it) != mm.XmlSerializer.serialize(expected_it):
        raise ValueError('Native integrator physics mismatch')
    metrics, removals = read(path / 'metrics.json'), read(path / 'removals.json')
    return {'path': path, 'meta': meta, 'arrays': arrays, 'active': active, 'system': system,
            'metrics': metrics, 'removals': removals}


def segments(output, identity, data):
    paths = list(output.glob('segment-*'))
    if any(not p.is_dir() or not p.name[8:].isascii() or not p.name[8:].isdigit() for p in paths):
        raise ValueError('Invalid committed segment name')
    paths.sort(key=lambda p: int(p.name[8:]))
    if not paths:
        raise ValueError('No committed segment; fresh destination cannot be silently restarted')
    previous_hash, previous_step, last = None, None, None
    metrics, removals = [], []
    seed = identity['initial_seed']
    stride = m._schedule(data['sample'])['collection_interval_ps']
    dt = data['sample']['drying']['dt_ps']
    for number, path in enumerate(paths):
        item = segment_data(path, identity, data)
        meta = item['meta']
        if (meta.get('sequence') != number or meta.get('previous_segment_sha256') != previous_hash or
                meta.get('previous_step') != previous_step or int(path.name[8:]) != meta['step']):
            raise ValueError('Committed segment numbering or chain discontinuity')
        if ((previous_step is None and meta['step'] != identity['start_step']) or
                (previous_step is not None and not previous_step < meta['step'] <= previous_step + m._schedule(data['sample'])['save_interval_ps'])):
            raise ValueError('Missing committed segment or invalid step continuity')
        expected_times = [] if previous_step is None else [s * dt for s in range(previous_step + stride, meta['step'] + 1, stride)]
        if [r['time_ps'] for r in item['metrics']] != expected_times:
            raise ValueError('Committed metrics do not cover every collection interval')
        if last is not None:
            expected_keep = list(last['arrays']['source_atom_indices'])
            seen = set()
            for event in item['removals']:
                if event['time_ps'] not in expected_times or set(event['molecule_ids']) - data['removable']:
                    raise ValueError('Invalid committed removal event')
                ids = event['molecule_ids']
                if seen.intersection(ids) or any(i not in last['active'] for i in ids):
                    raise ValueError('Molecule removed twice or absent before collection')
                seen.update(ids)
                dropped = [atom for molecule in ids for atom in data['molecules'][molecule]]
                if event['source_atom_indices'] != dropped:
                    raise ValueError('Removal source atom identity mismatch')
                expected_keep = [atom for atom in expected_keep if atom not in dropped]
            if not np.array_equal(item['arrays']['source_atom_indices'], expected_keep):
                raise ValueError('Committed molecule deletion history mismatch')
        elif item['removals']:
            raise ValueError('Initial segment cannot contain new removals')
        if item['removals']:
            seed = integrator_seed(identity['seed_base'] + round(item['removals'][-1]['time_ps'] / dt))
        if meta['context_seed'] != seed:
            raise ValueError('Recorded construction seed differs from deletion lineage')
        metrics.extend(item['metrics'])
        removals.extend(item['removals'])
        if meta.get('metric_count') != len(metrics) or meta.get('removal_count') != len(removals):
            raise ValueError('Committed interval record count mismatch')
        previous_hash, previous_step = m._digest(path / 'metadata.json'), meta['step']
        last = item
    last['metrics'], last['removals'] = metrics, removals
    receipt_path = output / 'progress.json'
    if receipt_path.exists():
        receipt = read(receipt_path)
        recorded = output / f"segment-{receipt['step']:012d}"
        if (receipt.get('identity_sha256') != digest_json(identity) or not recorded.is_dir() or
                receipt.get('sequence', -1) > last['meta']['sequence'] or
                m._digest(recorded / 'metadata.json') != receipt.get('metadata_sha256') or
                read(recorded / 'metadata.json')['sequence'] != receipt.get('sequence')):
            raise ValueError('Durable progress receipt identifies a missing or changed committed segment')
    else:
        status = read(output / 'run.json') if (output / 'run.json').exists() else {}
        if len(paths) > 1 or status.get('completed_ps', identity['start_step'] * dt) > identity['start_step'] * dt:
            raise ValueError('Durable progress receipt is missing')
    return last


def compare_reference(ref_energy, ref_forces, energy, forces):
    ref_forces, forces = np.asarray(ref_forces), np.asarray(forces)
    if (forces.shape != ref_forces.shape or not np.isfinite(ref_forces).all() or
            not np.isfinite(forces).all() or not np.isfinite([ref_energy, energy]).all()):
        raise ValueError('Migration energy/force reference is invalid')
    energy_delta = abs(float(energy) - float(ref_energy))
    force_delta = float(np.sqrt(np.mean((forces - ref_forces) ** 2)))
    energy_limit = max(1., 1e-5 * abs(float(ref_energy)))
    force_limit = max(.01, 1e-4 * float(np.sqrt(np.mean(ref_forces ** 2))))
    if energy_delta > energy_limit or force_delta > force_limit:
        raise ValueError('Migration energy/force comparison failed')
    return {'status': 'PASS', 'energy_delta_kj_mol': energy_delta, 'energy_limit_kj_mol': energy_limit,
            'force_rms_delta_kj_mol_nm': force_delta, 'force_rms_limit_kj_mol_nm': force_limit}


def compare_state(context, item, data):
    state = context.getState(getPositions=True, getVelocities=True, getParameters=True)
    arrays = item['arrays']
    for actual, name, tolerance in (
            (state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), 'positions_nm', 2e-5),
            (state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond), 'velocities_nm_ps', 2e-4),
            (state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer), 'box_vectors_nm', 1e-7)):
        if not np.allclose(actual, arrays[name], rtol=0, atol=tolerance):
            raise ValueError('Restart state mismatch: ' + name)
    if abs(state.getTime().value_in_unit(unit.picosecond) - float(arrays['time_ps'])) > 1e-7:
        raise ValueError('Restart time mismatch')
    portable = mm.XmlSerializer.deserialize((item['path'] / 'state.xml').read_text())
    if dict(state.getParameters()) != dict(portable.getParameters()):
        raise ValueError('Restart context parameters mismatch')
    return m._observe(context, data['box'], item['active'], data['protected'], data['sample'], data['film'])


def restore(item, data, platform, properties, *, portable=False, seed=None):
    arrays = item['arrays']
    seed = item['meta']['context_seed'] if seed is None else seed
    context, it = m._context(item['system'], arrays['positions_nm'], arrays['velocities_nm_ps'],
                            data['sample'], platform, seed, float(arrays['time_ps']), properties)
    if not portable:
        actual = runtime(context)
        for key, value in actual.items():
            if item['meta'].get(key) != value:
                raise ValueError('Native engine/platform/runtime mismatch: ' + key)
        if mm.XmlSerializer.serialize(it) != (item['path'] / 'integrator.xml').read_text():
            raise ValueError('Native context construction differs from saved integrator')
        context.loadCheckpoint((item['path'] / 'checkpoint.chk').read_bytes())
    else:
        context.setState(mm.XmlSerializer.deserialize((item['path'] / 'state.xml').read_text()))
    compare_state(context, item, data)
    state = context.getState(getEnergy=True, getForces=True)
    with np.load(item['path'] / 'reference.npz', allow_pickle=False) as z:
        comparison = compare_reference(float(z['potential_kj_mol']), z['forces_kj_mol_nm'],
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
    return context, it, comparison


def preflight(item, data, platform, properties, *, portable=False, seed=None):
    context, it, comparison = restore(item, data, platform, properties, portable=portable, seed=seed)
    saved = context.createCheckpoint()
    before = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    steps = min(100, m._schedule(data['sample'])['collection_interval_ps'])
    it.step(steps)
    m._observe(context, data['box'], item['active'], data['protected'], data['sample'], data['film'])
    context.loadCheckpoint(saved)
    compare_state(context, item, data)
    after = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    if abs(before - after) > .1:
        raise ValueError('Disposable checkpoint reload energy mismatch')
    result = {'status': 'PASS', 'disposable_steps': steps, 'production_probe_discarded': True,
              'checkpoint_reload': 'PASS', 'reference_comparison': comparison, **runtime(context)}
    del context, it
    return result


def save_segment(output, context, it, system, keep, active, step, seed, identity, data,
                 metrics, removals, previous=None):
    pending = output / ('.pending-' + uuid.uuid4().hex)
    pending.mkdir()
    state = context.getState(getPositions=True, getVelocities=True, getParameters=True,
                             getEnergy=True, getForces=True)
    time_ps = step * data['sample']['drying']['dt_ps']
    if not math.isclose(state.getTime().value_in_unit(unit.picosecond), time_ps, rel_tol=0, abs_tol=1e-7):
        raise ValueError('Context time differs from committed step')
    np.savez_compressed(pending / 'coordinates.npz',
        positions_nm=state.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
        velocities_nm_ps=state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
        source_atom_indices=keep, molecule_ids=np.array(list(active), dtype=np.int64),
        box_vectors_nm=np.diag(data['box']), time_ps=time_ps)
    np.savez_compressed(pending / 'reference.npz',
        potential_kj_mol=state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        forces_kj_mol_nm=state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
    (pending / 'checkpoint.chk').write_bytes(context.createCheckpoint())
    (pending / 'system.xml').write_text(mm.XmlSerializer.serialize(system))
    (pending / 'integrator.xml').write_text(mm.XmlSerializer.serialize(it))
    (pending / 'state.xml').write_text(mm.XmlSerializer.serialize(state))
    write_json(pending / 'metrics.json', metrics[0 if previous is None else previous['meta']['metric_count']:])
    write_json(pending / 'removals.json', removals[0 if previous is None else previous['meta']['removal_count']:])
    meta = {**identity, 'identity_sha256': digest_json(identity), 'step': step, 'time_ps': time_ps,
            'context_seed': seed, 'solvent_remaining': len(data['removable'].intersection(active)),
            'metric_count': len(metrics), 'removal_count': len(removals),
            'sequence': 0 if previous is None else previous['meta']['sequence'] + 1,
            'previous_step': None if previous is None else previous['meta']['step'],
            'previous_segment_sha256': None if previous is None else m._digest(previous['path'] / 'metadata.json'),
            'hashes': {name: m._digest(pending / name) for name in sorted(SEGMENT_FILES)}}
    write_json(pending / 'metadata.json', meta)
    for file in pending.iterdir():
        with file.open('rb') as handle:
            os.fsync(handle.fileno())
    destination = output / f'segment-{step:012d}'
    if destination.exists():
        raise FileExistsError(destination)
    pending.rename(destination)
    write_json(output / 'progress.json', {'step': step, 'sequence': meta['sequence'],
               'metadata_sha256': m._digest(destination / 'metadata.json'),
               'identity_sha256': digest_json(identity)})
    descriptor = os.open(output, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return {'path': destination, 'meta': meta}


def completed_status(output, identity, last):
    status = read(output / 'run.json') if (output / 'run.json').is_file() else {}
    if status.get('status') != 'COMPLETED':
        return None
    if (status.get('identity_sha256') != digest_json(identity) or
            status.get('completed_ps') != last['meta']['time_ps'] or
            status.get('solvent_remaining') != last['meta']['solvent_remaining']):
        raise ValueError('Completed status differs from committed endpoint')
    checked_hashes(output, status.get('final_hashes'), {'final.cif', 'final-system.xml', 'final-state.xml'})
    reason = completion_reason(last['meta']['solvent_remaining'], identity['stop_when_solvent_at_most'])
    if status.get('completion_reason') != (reason or 'TIME_CAP_REACHED') or (not reason and last['meta']['step'] != identity['target_step']):
        raise ValueError('Completed status lacks target or time-cap evidence')
    return status


def check_parent_binding(output, identity):
    if identity['restart_mode'] == 'fresh':
        return
    parent_identity = read(output / 'parent-input.json')
    parent_path = output / 'restart'
    if (digest_json(parent_identity) != identity['parent_identity_sha256'] or
            m._digest(parent_path / 'metadata.json') != identity['parent_segment_sha256']):
        raise ValueError('Bound parent provenance changed')
    meta = read(parent_path / 'metadata.json')
    if meta['identity_sha256'] != digest_json(parent_identity):
        raise ValueError('Bound parent identity mismatch')
    checked_hashes(parent_path, meta['hashes'], SEGMENT_FILES)
    if meta['step'] != identity['start_step'] or identity['target_step'] <= meta['step']:
        raise ValueError('Invalid bound parent extension interval')
    if not 0 <= identity['stop_when_solvent_at_most'] <= parent_identity['stop_when_solvent_at_most']:
        raise ValueError('Bound parent stopping policy changed')


def completion_reason(remaining, threshold):
    if remaining == 0:
        return 'SOLVENT_DEPLETED'
    return 'SOLVENT_TARGET_REACHED' if remaining <= threshold else None


def _fresh_context(data, platform, properties, seed, *, probe=False):
    cfg = initialization(data['sample'])
    system = m.make_system(data['source'], list(range(len(data['original']))), data['box'])
    path = data['folder'] / 'velocities.npy'
    velocities = np.load(path, allow_pickle=False) if path.exists() and cfg['velocity_mode'] == 'preserve' else None
    context, it = m._context(system, data['original'], velocities, data['sample'], platform, seed, 0., properties)
    if cfg['velocity_mode'] == 'thermal':
        context.setVelocitiesToTemperature(data['sample']['drying']['temperature_K'], seed)
        context.applyConstraints(data['sample']['wet']['constraint_tolerance'])
        context.applyVelocityConstraints(data['sample']['wet']['constraint_tolerance'])
    if 'minimize_max_iterations' in cfg:
        mm.LocalEnergyMinimizer.minimize(context, cfg['minimize_tolerance_kj_mol_nm'],
                                        min(20, cfg['minimize_max_iterations']) if probe else cfg['minimize_max_iterations'])
    if cfg['velocity_mode'] == 'thermal':
        context.setVelocitiesToTemperature(data['sample']['drying']['temperature_K'], seed)
    return system, context, it


def _fresh_preflight(data, platform, properties):
    cfg = initialization(data['sample'])
    if not cfg['preflight_steps']:
        return None
    system, context, it = _fresh_context(data, platform, properties, data['sample']['seeds']['thermostat'], probe=True)
    active = m.local_map(data['molecules'], np.arange(len(data['original'])))
    before, _, _ = m._observe(context, data['box'], active, data['protected'], data['sample'], data['film'])
    it.step(cfg['preflight_steps'])
    after, _, observation = m._observe(context, data['box'], active, data['protected'], data['sample'], data['film'])
    ids = [i for molecule in data['protected'] for i in active[molecule]]
    mobility = float(np.max(np.linalg.norm(after[ids] - before[ids], axis=1)))
    if mobility < 1e-5:
        raise ValueError('Disposable preflight retained molecules did not move')
    checkpoint = context.createCheckpoint()
    context.loadCheckpoint(checkpoint)
    _, _, reloaded = m._observe(context, data['box'], active, data['protected'], data['sample'], data['film'])
    if abs(observation['potential_kj_mol'] - reloaded['potential_kj_mol']) > .1:
        raise ValueError('Disposable fresh checkpoint reload failed')
    result = {'status': 'PASS', 'disposable_steps': cfg['preflight_steps'], 'max_solute_motion_nm': mobility,
              'production_probe_discarded': True, 'checkpoint_reload': 'PASS', **runtime(context)}
    del context, it, system
    return result


def _copy_migration_film(data, destination, lineage):
    shutil.copytree(data['folder'], destination)
    sample = read(destination / 'sample.json')
    sample['lineage_id'] = lineage
    write_json(destination / 'sample.json', sample)
    manifest = read(destination / 'manifest.json')
    manifest.update(lineage_id=lineage, sample_identity=sample_identity(load_sample(destination / 'sample.json')),
                    migration_parent_lineage_id=data['sample']['lineage_id'],
                    migration_parent_manifest_sha256=m._digest(data['folder'] / 'manifest.json'))
    manifest['hashes']['sample.json'] = m._digest(destination / 'sample.json')
    write_json(destination / 'manifest.json', manifest)
    return load_inputs(destination)


@contextmanager
def _lock(output):
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def disk_admission(data, path, step, target, minimum_free_gib, segment=None):
    """Conservative remaining snapshots plus a separate operational free-space floor."""
    stride = m._schedule(data['sample'])['save_interval_ps']
    # Bound XML/state, binary checkpoint, uncompressed arrays, forces and interval records.
    segment_bytes = (1024 * len(data['original']) + 65536 +
                     2 * (data['folder'] / 'system.xml').stat().st_size)
    if segment is not None:
        segment_bytes = max(segment_bytes, sum(p.stat().st_size for p in segment.iterdir() if p.is_file()))
    snapshots = math.ceil(max(0, target - step) / stride) + 2
    projected = math.ceil(1.25 * snapshots * segment_bytes)
    location = Path(path)
    while not location.exists():
        location = location.parent
    free = shutil.disk_usage(location).free
    required = projected + math.ceil(minimum_free_gib * 1024 ** 3)
    return {'available_bytes': free, 'required_bytes': required,
            'projected_remaining_bytes': projected, 'projected_snapshots': snapshots,
            'segment_reserve_bytes': segment_bytes, 'minimum_free_gib': minimum_free_gib,
            'admitted': free >= required}


def execute(prepared_dir, output_dir, *, mode, platform=None, platform_properties=None,
            runtime_limit_hours=None, minimum_free_gib=None, parent_run=None,
            additional_duration_ps=None, stop_when_solvent_at_most=None, lineage_id=None, seed=None):
    output = Path(output_dir).resolve()
    if mode != 'resume' and output.exists():
        raise FileExistsError(output)
    if mode == 'resume' and not output.is_dir():
        raise FileNotFoundError(output)
    data = load_inputs(prepared_dir)
    cfg = data['sample']['drying']
    if minimum_free_gib is None:
        minimum_free_gib = cfg.get('minimum_free_gib', 0)
    if runtime_limit_hours is None:
        runtime_limit_hours = cfg.get('runtime_limit_hours')
    for name, value in [('minimum_free_gib', minimum_free_gib), ('runtime_limit_hours', runtime_limit_hours),
                        ('runtime_free_gib', cfg.get('runtime_free_gib', 0))]:
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(name + ' must be finite and nonnegative')
    schedule = m._schedule(data['sample'])
    parent = parent_identity = None
    identity = None
    if mode == 'resume':
        identity = read(output / 'input.json')
        check_identity(identity, data)
        check_parent_binding(output, identity)
        platform = platform or identity['platform']
        platform_properties = identity['platform_context_properties'] if platform_properties is None else platform_properties
    elif mode != 'fresh':
        parent_dir = Path(parent_run).resolve()
        parent_identity = read(parent_dir / 'input.json')
        check_identity(parent_identity, data)
        parent = segments(parent_dir, parent_identity, data)
        if completed_status(parent_dir, parent_identity, parent) is None:
            raise ValueError('Continuation requires a verified completed parent; use native resume for pauses')
        duration = additional_duration_ps
        ratio = duration / data['sample']['drying']['dt_ps'] if type(duration) in (int, float) else math.nan
        if not math.isfinite(ratio) or ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-7) or round(ratio) % schedule['collection_interval_ps']:
            raise ValueError('Additional duration must be positive, finite and collection-aligned')
        threshold = parent_identity['stop_when_solvent_at_most'] if stop_when_solvent_at_most is None else stop_when_solvent_at_most
        if type(threshold) is not int or not 0 <= threshold <= parent_identity['stop_when_solvent_at_most']:
            raise ValueError('Continuation may only retain or explicitly tighten the stopping threshold')
        if parent['meta']['solvent_remaining'] <= threshold:
            raise ValueError('Requested solvent target already reached; no extension needed')
        platform = platform or parent_identity['platform']
        if mode == 'native_continuation':
            platform_properties = parent_identity['platform_context_properties'] if platform_properties is None else platform_properties
        else:
            if (not isinstance(lineage_id, str) or not lineage_id.strip() or lineage_id != lineage_id.strip()
                    or lineage_id == data['sample']['lineage_id']):
                raise ValueError('Portable migration requires a distinct explicit lineage_id')
            if (type(seed) is not int or not 1 <= seed <= 2147483647 or seed in
                    (parent_identity['seed_base'], parent['meta']['context_seed'])):
                raise ValueError('Portable migration requires a distinct positive signed-32-bit seed')
    platform = platform or 'Reference'
    properties = platform_properties or {}
    if not isinstance(properties, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in properties.items()):
        raise ValueError('Platform properties must be strings')
    if mode != 'resume':
        start = parent['meta']['step'] if parent is not None else 0
        target = start + round(additional_duration_ps / cfg['dt_ps']) if parent is not None else schedule['duration_ps']
        admission = disk_admission(data, output.parent, start, target, minimum_free_gib,
                                   parent['path'] if parent is not None else None)
        if not admission['admitted']:
            raise OSError('Insufficient free space for initial checkpoint and bounded remaining output: ' + json.dumps(admission))
        # All input, policy and parent checks precede creating the new destination.
        output.mkdir(parents=True)
    with _lock(output):
        try:
            return _execute_locked(output, data, mode, platform, properties, runtime_limit_hours,
                                   minimum_free_gib, identity, parent, parent_identity,
                                   additional_duration_ps, stop_when_solvent_at_most, lineage_id, seed)
        except BaseException as exc:
            status = read(output / 'run.json') if (output / 'run.json').is_file() else {}
            if status.get('status') == 'COMPLETED':
                # A refused read/restore must not invalidate an existing completed run.
                raise
            status.update(status='FAILED', error=repr(exc), restart='Native resume uses the latest verified committed segment')
            try:
                write_json(output / 'run.json', status)
            except OSError:
                pass  # Preserve the original exception if the disk itself is full.
            raise


def _execute_locked(output, data, mode, platform, properties, runtime_limit_hours, minimum_free_gib,
                    identity, parent, parent_identity, additional_duration_ps, threshold, lineage_id, seed):
    cfg, schedule = data['sample']['drying'], m._schedule(data['sample'])
    probe = None
    previous = None
    if mode == 'resume':
        previous = segments(output, identity, data)
        admission = disk_admission(data, output, previous['meta']['step'], identity['target_step'],
                                   minimum_free_gib, previous['path'])
        if not admission['admitted'] and completed_status(output, identity, previous) is None:
            status = {**identity, 'identity_sha256': digest_json(identity), 'status': 'PAUSED_DISK_LIMIT',
                      'completed_ps': previous['meta']['time_ps'], 'solvent_remaining': previous['meta']['solvent_remaining'],
                      'target_ps': identity['target_step'] * cfg['dt_ps'], 'parent_time_ps': identity['start_step'] * cfg['dt_ps'],
                      'continuation_completed_ps': (previous['meta']['step'] - identity['start_step']) * cfg['dt_ps'],
                      'prepared_dir': str(data['folder']), 'disk_admission': admission,
                      'original_molecule_ids': list(previous['active']), 'scientific_validation': 'NOT_ESTABLISHED',
                      'dry_film_formed': 'NOT_ESTABLISHED', 'polymerization': 'NOT_PERFORMED'}
            write_json(output / 'run.json', status)
            return status
        # Runtime and checkpoint validation still apply to an already-completed run.
        context, it, _ = restore(previous, data, platform, properties)
        completed = completed_status(output, identity, previous)
        if completed is not None:
            del context, it
            return completed
        del context, it
        preflight(previous, data, platform, properties)
        context, it, _ = restore(previous, data, platform, properties)
        system, seed = previous['system'], previous['meta']['context_seed']
        step, keep = previous['meta']['step'], previous['arrays']['source_atom_indices']
        metrics, removals = previous['metrics'], previous['removals']
        if (output / 'preflight.json').exists():
            probe = read(output / 'preflight.json')
    elif mode == 'fresh':
        probe = _fresh_preflight(data, platform, properties)
        seed_base = data['sample']['seeds']['thermostat']
        seed = integrator_seed(seed_base + (initialization(data['sample'])['velocity_mode'] == 'thermal'))
        system, context, it = _fresh_context(data, platform, properties, seed)
        step, keep, metrics, removals = 0, np.arange(len(data['original']), dtype=np.int64), [], []
        identity = {**base_identity(data), **runtime(context), 'restart_mode': 'fresh',
                    'start_step': 0, 'target_step': schedule['duration_ps'], 'seed_base': seed_base,
                    'initial_seed': seed, 'stop_when_solvent_at_most': cfg['stop_when_solvent_at_most']}
    else:
        portable = mode == 'portable_state_branch'
        probe = preflight(parent, data, platform, properties, portable=portable, seed=seed)
        shutil.copytree(parent['path'], output / 'restart')
        write_json(output / 'parent-input.json', parent_identity)
        step, keep = parent['meta']['step'], parent['arrays']['source_atom_indices']
        seed = seed if portable else parent['meta']['context_seed']
        context, it, _ = restore(parent, data, platform, properties, portable=portable, seed=seed)
        system, metrics, removals = parent['system'], [], []
        if portable:
            data = _copy_migration_film(data, output / 'prepared', lineage_id)
        identity = {**base_identity(data), **runtime(context), 'restart_mode': mode,
                    'start_step': step, 'target_step': step + round(additional_duration_ps / cfg['dt_ps']),
                    'additional_duration_ps': additional_duration_ps,
                    'seed_base': seed if portable else parent_identity['seed_base'], 'initial_seed': seed,
                    'stop_when_solvent_at_most': parent_identity['stop_when_solvent_at_most'] if threshold is None else threshold,
                    'parent_identity_sha256': digest_json(parent_identity),
                    'parent_segment_sha256': m._digest(parent['path'] / 'metadata.json'),
                    'parent_lineage_id': parent_identity['lineage_id'],
                    'parent_stop_when_solvent_at_most': parent_identity['stop_when_solvent_at_most'],
                    'native_rng_continuity': not portable}
    active = m.local_map(data['molecules'], keep)
    m._observe(context, data['box'], active, data['protected'], data['sample'], data['film'])
    if mode != 'resume':
        write_json(output / 'input.json', identity)
        if probe is not None:
            write_json(output / 'preflight.json', probe)
        previous = save_segment(output, context, it, system, keep, active, step, seed, identity,
                                data, metrics, removals)
    status = {**identity, 'identity_sha256': digest_json(identity), 'status': 'RUNNING',
              'target_ps': identity['target_step'] * cfg['dt_ps'],
              'parent_time_ps': identity['start_step'] * cfg['dt_ps'],
              'prepared_dir': str(data['folder']), 'preflight': probe,
              'scientific_validation': 'NOT_ESTABLISHED', 'dry_film_formed': 'NOT_ESTABLISHED',
              'polymerization': 'NOT_PERFORMED'}
    started = time.monotonic()
    while True:
        remaining = len(data['removable'].intersection(active))
        reason = completion_reason(remaining, identity['stop_when_solvent_at_most'])
        status.update(completed_ps=step * cfg['dt_ps'], solvent_remaining=remaining,
                      continuation_completed_ps=(step - identity['start_step']) * cfg['dt_ps'],
                      original_molecule_ids=list(active))
        if step >= identity['target_step'] or reason:
            break
        admission = disk_admission(data, output, step, identity['target_step'],
                                   data['sample']['drying'].get('runtime_free_gib', 0), previous['path'])
        status['disk_admission'] = admission
        if not admission['admitted']:
            if previous['meta']['step'] != step:
                previous = save_segment(output, context, it, system, keep, active, step, seed, identity,
                                        data, metrics, removals, previous)
            status['status'] = 'PAUSED_DISK_LIMIT'
            write_json(output / 'metrics.json', metrics)
            write_json(output / 'removals.json', removals)
            write_json(output / 'run.json', status)
            del context, it
            return status
        it.step(schedule['collection_interval_ps'])
        step += schedule['collection_interval_ps']
        positions, velocities, observation = m._observe(context, data['box'], active, data['protected'], data['sample'], data['film'])
        deleted = m.vapor_molecules(positions, active, data['removable'], data['film']['center_nm'], data['film']['halfwidth_nm'])
        if deleted:
            drop = [i for molecule in deleted for i in active[molecule]]
            mask = np.ones(len(keep), dtype=bool)
            mask[drop] = False
            lost_mass = sum(system.getParticleMass(i).value_in_unit(unit.dalton) for i in drop)
            removals.append({'time_ps': step * cfg['dt_ps'], 'molecule_ids': deleted,
                             'source_atom_indices': keep[drop].tolist(), 'removed_mass_dalton': float(lost_mass)})
            keep, positions, velocities = keep[mask], positions[mask], velocities[mask]
            del context, it, system
            seed = integrator_seed(identity['seed_base'] + step)
            system = m.make_system(data['source'], keep, data['box'])
            context, it = m._context(system, positions, velocities, data['sample'], platform, seed,
                                    step * cfg['dt_ps'], properties)
            active = m.local_map(data['molecules'], keep)
            m._observe(context, data['box'], active, data['protected'], data['sample'], data['film'])
        remaining = len(data['removable'].intersection(active))
        metrics.append({'time_ps': step * cfg['dt_ps'], **observation, 'energy_before_collection': True,
                        'removed_molecules': len(deleted), 'solvent_remaining': remaining,
                        'number_flux_per_nm2_ps': len(deleted) / (2 * data['box'][0] * data['box'][1] * cfg['collection_interval_ps'])})
        init = initialization(data['sample'])
        pilot_step = round(init['pilot_duration_ps'] / cfg['dt_ps'])
        if pilot_step and step == pilot_step and identity['start_step'] < pilot_step:
            mean = float(np.mean([row['temperature_K'] for row in metrics if row['time_ps'] <= init['pilot_duration_ps'] + 1e-9]))
            bounds = init['pilot_temperature_bounds_K']
            if not bounds[0] <= mean <= bounds[1]:
                raise ValueError('Pilot mean temperature outside configured numerical bounds')
            write_json(output / 'pilot.json', {'status': 'PASS', 'duration_ps': init['pilot_duration_ps'],
                       'mean_temperature_K': mean, 'solvent_remaining': remaining, 'scientific_convergence': 'NOT_ESTABLISHED'})
        reason = completion_reason(remaining, identity['stop_when_solvent_at_most'])
        limit = runtime_limit_hours is not None and time.monotonic() - started >= runtime_limit_hours * 3600
        disk_limit = not disk_admission(data, output, step, identity['target_step'],
                                       data['sample']['drying'].get('runtime_free_gib', 0), previous['path'])['admitted']
        if (step % schedule['save_interval_ps'] == 0 or step == identity['target_step'] or reason
                or step == pilot_step or disk_limit):
            previous = save_segment(output, context, it, system, keep, active, step, seed, identity,
                                    data, metrics, removals, previous)
            status.update(completed_ps=step * cfg['dt_ps'], solvent_remaining=remaining,
                          continuation_completed_ps=(step - identity['start_step']) * cfg['dt_ps'],
                          original_molecule_ids=list(active))
            write_json(output / 'run.json', status)
            if step < identity['target_step'] and not reason and (limit or disk_limit):
                status['status'] = 'PAUSED_DISK_LIMIT' if disk_limit else 'PAUSED_RUNTIME_LIMIT'
                write_json(output / 'metrics.json', metrics)
                write_json(output / 'removals.json', removals)
                write_json(output / 'run.json', status)
                del context, it
                return status
    positions = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    model = app.Modeller(data['top'], data['original'] * unit.nanometer)
    model.delete([r for r in data['top'].residues() if r.index not in active])
    pending = output / ('.final-' + uuid.uuid4().hex)
    pending.mkdir()
    with (pending / 'final.cif').open('w') as handle:
        app.PDBxFile.writeFile(model.topology, positions * unit.nanometer, handle)
    (pending / 'final-system.xml').write_text(mm.XmlSerializer.serialize(system))
    (pending / 'final-state.xml').write_text(mm.XmlSerializer.serialize(context.getState(getPositions=True, getVelocities=True, getParameters=True)))
    for file in pending.iterdir():
        os.replace(file, output / file.name)
    pending.rmdir()
    status.update(status='COMPLETED', completion_reason=reason or 'TIME_CAP_REACHED',
                  final_structure_sha256=m._digest(output / 'final.cif'),
                  final_hashes={name: m._digest(output / name) for name in ('final.cif', 'final-system.xml', 'final-state.xml')})
    write_json(output / 'metrics.json', metrics)
    write_json(output / 'removals.json', removals)
    write_json(output / 'run.json', status)
    del context, it
    return status
