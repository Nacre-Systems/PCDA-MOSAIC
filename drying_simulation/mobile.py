"""Fixed-area free-standing film preparation and bounded exploratory evaporation.

Geometry and force construction derive from preserved sources 039–042. Species
roles, counts, molecular identities and physical settings now come from inputs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np
import openmm as mm
from openmm import app, unit
from drying_simulation.projection import checked_indices, project_system


def orthorhombic_box(box):
    box = np.asarray(box, float)
    if box.shape == (3, 3):
        if not np.allclose(box, np.diag(np.diag(box)), rtol=0, atol=1e-10):
            raise ValueError('Only orthorhombic boxes are supported')
        box = np.diag(box)
    if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0):
        raise ValueError('Finite positive orthorhombic box required')
    return box.copy()


def open_film(positions, box, molecules, bonds, multiplier):
    """Unwrap each connected molecule and expand z without scaling coordinates."""
    x = np.asarray(positions, float)
    box = orthorhombic_box(box)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError('Finite N by 3 positions required')
    if not math.isfinite(multiplier) or multiplier <= 1:
        raise ValueError('Vacuum box multiplier must exceed one')
    flat = [i for ids in molecules.values() for i in ids]
    if sorted(checked_indices(flat, len(x))) != list(range(len(x))):
        raise ValueError('Molecules must partition all atoms')
    owner = {i: molecule for molecule, ids in molecules.items() for i in ids}
    adjacent = [[] for _ in x]
    for a, b in bonds:
        checked_indices([a, b], len(x))
        if owner[a] != owner[b]:
            raise ValueError('Bond crosses molecular residues')
        adjacent[a].append(b)
        adjacent[b].append(a)
    y = x.copy()
    for ids in molecules.values():
        if len(ids) == 0:
            raise ValueError('Empty molecule')
        seen, pending = {ids[0]}, [ids[0]]
        while pending:
            a = pending.pop()
            for b in adjacent[a]:
                delta = x[b] - x[a]
                delta -= box * np.rint(delta / box)
                target = y[a] + delta
                if b in seen:
                    if not np.allclose(y[b], target, rtol=0, atol=1e-7):
                        raise ValueError('Molecule winds through periodic cell')
                    continue
                y[b] = target
                seen.add(b)
                pending.append(b)
        if seen != set(ids):
            raise ValueError('Each molecular residue must be connected')
        y[ids] -= box * np.floor(y[ids].mean(axis=0) / box)
    expanded = box.copy()
    expanded[2] *= multiplier
    y[:, 2] += (expanded[2] - box[2]) / 2
    return y, expanded


def local_map(molecules, keep):
    """Map source atoms to current order while retaining original molecule IDs."""
    flat = [i for ids in molecules.values() for i in ids]
    if not flat or sorted(checked_indices(flat, len(flat))) != list(range(len(flat))):
        raise ValueError('Source molecules must partition all atom indices')
    keep = checked_indices(keep, len(flat))
    inverse = {source: local for local, source in enumerate(keep)}
    result = {}
    for molecule_id, ids in molecules.items():
        present = [i in inverse for i in ids]
        if any(present) and not all(present):
            raise ValueError('Partial molecule in retained atom map')
        if all(present):
            result[molecule_id] = [inverse[i] for i in ids]
    return result


def vapor_molecules(positions, molecules, removable, center, halfwidth):
    """Collect solvent only when every atom lies beyond the same fixed plane."""
    return [molecule_id for molecule_id, ids in molecules.items()
            if molecule_id in removable and
            (np.all(positions[ids, 2] > center + halfwidth) or
             np.all(positions[ids, 2] < center - halfwidth))]


def make_system(source, keep, box):
    """Preserve surviving parameters, adding the neutral-cell dipole correction."""
    box = orthorhombic_box(box)
    system = project_system(source, keep)
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*v) for v in np.diag(box)))
    if any(system.getParticleMass(i).value_in_unit(unit.dalton) <= 0
           for i in range(system.getNumParticles())):
        raise ValueError('All film atoms must be mobile')
    nonbonded = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(nonbonded) != 1 or nonbonded[0].getNonbondedMethod() != mm.NonbondedForce.PME:
        raise ValueError('One standard PME NonbondedForce is required')
    if 2 * nonbonded[0].getCutoffDistance().value_in_unit(unit.nanometer) >= min(box):
        raise ValueError('Box must exceed twice the nonbonded cutoff')
    # The homogeneous bulk dispersion correction is inappropriate in liquid/vacuum.
    nonbonded[0].setUseDispersionCorrection(False)
    charges = [nonbonded[0].getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
               for i in range(system.getNumParticles())]
    if not np.isfinite(charges).all() or abs(sum(charges)) > 1e-6:
        raise ValueError('Slab correction requires a neutral cell')
    dipole = mm.CustomExternalForce('q*z')
    dipole.addPerParticleParameter('q')
    for i, charge in enumerate(charges):
        dipole.addParticle(i, [float(charge)])
    correction = mm.CustomCVForce(f'{2 * np.pi * 138.935456 / np.prod(box):.17g}*Mz^2')
    correction.addCollectiveVariable('Mz', dipole)
    correction.setName('Yeh-Berkowitz neutral slab correction')
    system.addForce(correction)
    return system


def _digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _schedule(sample):
    cfg = sample['drying']
    for key in ('periodic_z_margin_nm', 'solute_collection_margin_nm'):
        value = cfg.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'drying.{key} must be explicitly positive and finite')
    if cfg['solute_collection_margin_nm'] >= cfg['vapor_gap_nm']:
        raise ValueError('Solute margin must be smaller than vapor gap')
    steps = {}
    for name in ('duration_ps', 'collection_interval_ps', 'save_interval_ps'):
        ratio = cfg[name] / cfg['dt_ps']
        steps[name] = round(ratio)
        if steps[name] < 1 or not math.isclose(ratio, steps[name], rel_tol=0, abs_tol=1e-7):
            raise ValueError(f'{name} must be an integer number of timesteps')
    for name in ('duration_ps', 'save_interval_ps'):
        if steps[name] % steps['collection_interval_ps']:
            raise ValueError(f'{name} must be a multiple of collection_interval_ps')
    return steps


def _neutral_molecules(system, molecules):
    nonbonded = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(nonbonded) != 1:
        raise ValueError('One NonbondedForce is required')
    charges = np.array([nonbonded[0].getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                        for i in range(system.getNumParticles())])
    if not np.isfinite(charges).all() or any(abs(charges[ids].sum()) > 1e-6 for ids in molecules.values()):
        raise ValueError('Every retained or removable molecule must be neutral')


def prepare_film(prepared_dir, output_dir, *, lineage_id):
    """Open a verified wet snapshot into a distinct, explicit drying lineage."""
    from workflow_config import write_json
    from wet_simulation.prepare import load_prepared, write_bundle

    source_dir, output = Path(prepared_dir), Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    sample, source, top, positions, parent = load_prepared(source_dir)
    if (not isinstance(lineage_id, str) or not lineage_id.strip() or
            lineage_id != lineage_id.strip() or lineage_id == sample['lineage_id']):
        raise ValueError('A distinct nonempty drying lineage_id is required')
    _schedule(sample)
    molecules = {item['molecule_id']: list(range(item['atom_start'], item['atom_start'] + item['atom_count']))
                 for item in parent['molecules']}
    _neutral_molecules(source, molecules)
    removed_barostats = []
    # Opening a slab removes only the supported bulk pressure controller.
    for i in range(source.getNumForces() - 1, -1, -1):
        if isinstance(source.getForce(i), mm.MonteCarloBarostat):
            removed_barostats.append(type(source.getForce(i)).__name__)
            source.removeForce(i)
    cfg = sample['drying']
    old_box = orthorhombic_box(sample['box_nm'])
    positions, box = open_film(positions, old_box, molecules,
                               [(a.index, b.index) for a, b in top.bonds()],
                               cfg['vacuum_box_multiplier_z'])
    center, halfwidth = box[2] / 2, old_box[2] / 2 + cfg['vapor_gap_nm']
    if center - halfwidth <= cfg['periodic_z_margin_nm']:
        raise ValueError('Vacuum box does not contain the collection planes and periodic margin')
    if np.any(np.abs(positions[:, 2] - center) >= halfwidth):
        raise ValueError('Initial molecule already reaches the collection region')
    velocities = None
    if (source_dir / 'velocities.npy').exists():
        if 'velocities.npy' not in parent['hashes']:
            raise ValueError('Parent velocities are not hash-verified')
        velocities = np.load(source_dir / 'velocities.npy', allow_pickle=False)
        if velocities.shape != positions.shape or not np.isfinite(velocities).all():
            raise ValueError('Invalid parent velocities')
    system = make_system(source, list(range(len(positions))), box)
    parent_lineage = sample['lineage_id']
    sample = {**sample, 'lineage_id': lineage_id, 'box_nm': box.tolist()}
    top.setPeriodicBoxVectors(np.diag(box) * unit.nanometer)
    output.mkdir(parents=True, exist_ok=False)
    manifest = write_bundle(output, sample, system, top, positions, parent['molecules'], {
        'stage': 'drying_prepared', 'parent_stage': parent['stage'],
        'parent_lineage_id': parent_lineage, 'parent_sample_identity': parent['sample_identity'],
        'parent_manifest_sha256': _digest(source_dir / 'manifest.json'),
        'removed_barostats': removed_barostats,
        'velocity_initialization': 'preserved_wet_snapshot' if velocities is not None else 'seeded_thermal',
        'scientific_validation': 'NOT_ESTABLISHED',
    })
    (output / 'source-system.xml').write_text(mm.XmlSerializer.serialize(source))
    if velocities is not None:
        np.save(output / 'velocities.npy', velocities, allow_pickle=False)
    write_json(output / 'film.json', {'center_nm': center, 'halfwidth_nm': halfwidth,
                                     'parent_box_nm': old_box.tolist(),
                                     'slab_correction': 'neutral Yeh-Berkowitz',
                                     'bulk_dispersion_correction': False, 'fixed_lateral_area': True})
    manifest['hashes'] = {str(p.relative_to(output)): _digest(p) for p in sorted(output.rglob('*'))
                          if p.is_file() and p.name != 'manifest.json'}
    write_json(output / 'manifest.json', manifest)
    return manifest


def load_film(folder):
    """Reject incomplete or changed bundles before a fresh Context is constructed."""
    from workflow_config import load_sample, sample_identity, template_path
    from wet_simulation.prepare import assemble

    folder = Path(folder).resolve()
    manifest = json.loads((folder / 'manifest.json').read_text())
    required = {'sample.json', 'system.xml', 'source-system.xml', 'structure.cif', 'positions.npy', 'film.json'}
    hashes = manifest.get('hashes', {})
    if (manifest.get('schema_version') != 1 or manifest.get('stage') != 'drying_prepared'
            or not isinstance(hashes, dict) or not required.issubset(hashes)):
        raise ValueError('Incomplete or unsupported drying bundle')
    for name, expected in hashes.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or _digest(path) != expected:
            raise ValueError(f'Drying input hash mismatch: {name}')
    sample = load_sample(folder / 'sample.json')
    for species in sample['species']:
        for key in ('template_pdb', 'template_xml'):
            path = template_path(sample, species, key).resolve()
            if not path.is_relative_to(folder) or str(path.relative_to(folder)) not in hashes:
                raise ValueError('Drying template missing from manifest hashes')
    if (sample_identity(sample) != manifest.get('sample_identity') or
            sample['lineage_id'] != manifest.get('lineage_id') or sample['sample_id'] != manifest.get('sample_id')):
        raise ValueError('Drying sample or lineage identity mismatch')
    _schedule(sample)
    _, expected_top, expected_molecules = assemble(sample)
    pdb = app.PDBxFile(str(folder / 'structure.cif'))
    identities = lambda top: [(r.name, [(a.name, a.element.symbol if a.element else None) for a in r.atoms()])
                              for r in top.residues()]
    if (identities(pdb.topology) != identities(expected_top) or manifest.get('molecules') != expected_molecules or
            manifest.get('molecule_ids') != [m['molecule_id'] for m in expected_molecules]):
        raise ValueError('Drying topology or molecule identity mismatch')
    source = mm.XmlSerializer.deserialize((folder / 'source-system.xml').read_text())
    positions = np.load(folder / 'positions.npy', allow_pickle=False)
    if positions.shape != (source.getNumParticles(), 3) or not np.isfinite(positions).all():
        raise ValueError('Invalid drying position array')
    if source.getNumParticles() != expected_top.getNumAtoms():
        raise ValueError('Drying particle count differs from molecular templates')
    box = orthorhombic_box(sample['box_nm'])
    if not np.allclose(pdb.positions.value_in_unit(unit.nanometer), positions, rtol=0, atol=1e-4):
        raise ValueError('Drying structure and positions disagree')
    if not np.allclose(pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer), np.diag(box), rtol=0, atol=1e-4):
        raise ValueError('Drying topology and sample boxes disagree')
    system = make_system(source, list(range(len(positions))), box)
    saved = mm.XmlSerializer.deserialize((folder / 'system.xml').read_text())
    if mm.XmlSerializer.serialize(system) != mm.XmlSerializer.serialize(saved):
        raise ValueError('Reconstructed film System differs from prepared System')
    molecules = {m['molecule_id']: list(range(m['atom_start'], m['atom_start'] + m['atom_count']))
                 for m in expected_molecules}
    _neutral_molecules(source, molecules)
    film = json.loads((folder / 'film.json').read_text())
    expected_parent = box.copy()
    expected_parent[2] /= sample['drying']['vacuum_box_multiplier_z']
    if (not np.allclose(film['parent_box_nm'], expected_parent, rtol=0, atol=1e-8) or
            not math.isclose(film['center_nm'], box[2] / 2, abs_tol=1e-8) or
            not math.isclose(film['halfwidth_nm'], expected_parent[2] / 2 + sample['drying']['vapor_gap_nm'], abs_tol=1e-8)):
        raise ValueError('Collection geometry differs from configured film')
    if (folder / 'velocities.npy').exists():
        if 'velocities.npy' not in hashes:
            raise ValueError('Unverified velocity file')
        velocity = np.load(folder / 'velocities.npy', allow_pickle=False)
        if velocity.shape != positions.shape or not np.isfinite(velocity).all():
            raise ValueError('Invalid initial film velocities')
    return sample, system, expected_top, positions, manifest


def _platform_properties(platform, requested):
    defaults = {'Threads': '2'} if platform == 'CPU' else (
        {'Precision': 'mixed', 'DeviceIndex': '0', 'DisablePmeStream': 'true'} if platform == 'CUDA' else {})
    return {**defaults, **(requested or {})}


def _context(system, positions, velocities, sample, platform, seed, time_ps, platform_properties=None):
    cfg = sample['drying']
    integrator = mm.LangevinMiddleIntegrator(cfg['temperature_K'] * unit.kelvin,
                                           cfg['friction_per_ps'] / unit.picosecond,
                                           cfg['dt_ps'] * unit.picosecond)
    integrator.setConstraintTolerance(sample['wet']['constraint_tolerance'])
    integrator.setRandomNumberSeed(seed)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform),
                         _platform_properties(platform, platform_properties))
    context.setPositions(positions * unit.nanometer)
    context.setTime(time_ps * unit.picosecond)
    if velocities is None:
        context.setVelocitiesToTemperature(cfg['temperature_K'] * unit.kelvin, sample['seeds']['velocities'])
    else:
        # Deletion transfers the surviving velocities without drawing new noise.
        context.setVelocities(velocities * unit.nanometer / unit.picosecond)
    context.applyConstraints(sample['wet']['constraint_tolerance'])
    context.applyVelocityConstraints(sample['wet']['constraint_tolerance'])
    return context, integrator


def _observe(context, box, active, protected, sample, film):
    state = context.getState(getPositions=True, getVelocities=True, getEnergy=True)
    positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    velocities = state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
    pe = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    ke = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
    if not np.isfinite(positions).all() or not np.isfinite(velocities).all() or not np.isfinite([pe, ke]).all():
        raise ValueError('Nonfinite drying state')
    margin = sample['drying']['periodic_z_margin_nm']
    if positions[:, 2].min() <= margin or positions[:, 2].max() >= box[2] - margin:
        raise ValueError('Atom approaches periodic z image')
    retained = [i for molecule in protected for i in active[molecule]]
    if np.any(np.abs(positions[retained, 2] - film['center_nm']) >=
              film['halfwidth_nm'] - sample['drying']['solute_collection_margin_nm']):
        raise ValueError('Retained solute approaches collection plane')
    dof = 3 * len(positions) - context.getSystem().getNumConstraints()
    if any(isinstance(f, mm.CMMotionRemover) for f in context.getSystem().getForces()):
        dof -= 3
    if dof <= 0:
        raise ValueError('No mobile temperature degrees of freedom')
    temperature = 2 * ke / (dof * .008314462618)
    bounds = sample['drying'].get('temperature_bounds_K')
    if bounds is not None and not bounds[0] < temperature < bounds[1]:
        raise ValueError('Numerical temperature guard exceeded')
    if not np.allclose(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer),
                       np.diag(box), rtol=0, atol=1e-10):
        raise ValueError('Drying box changed')
    return positions, velocities, {'potential_kj_mol': float(pe), 'kinetic_kj_mol': float(ke),
                                  'temperature_K': float(temperature)}


def run_fresh(prepared_dir, output_dir, *, platform='Reference', platform_properties=None,
              runtime_limit_hours=None, minimum_free_gib=None):
    """Start a new bounded trial, with optional operational pause limits."""
    from drying_simulation.restart import execute
    return execute(prepared_dir, output_dir, mode='fresh', platform=platform,
                   platform_properties=platform_properties, runtime_limit_hours=runtime_limit_hours,
                   minimum_free_gib=minimum_free_gib)


def run_resume(prepared_dir, output_dir, *, platform=None, platform_properties=None,
               runtime_limit_hours=None, minimum_free_gib=None):
    """Restore only a verified native checkpoint, never a portable fallback."""
    from drying_simulation.restart import execute
    return execute(prepared_dir, output_dir, mode='resume', platform=platform,
                   platform_properties=platform_properties, runtime_limit_hours=runtime_limit_hours,
                   minimum_free_gib=minimum_free_gib)


def continue_run(prepared_dir, parent_run, output_dir, *, additional_duration_ps,
                 stop_when_solvent_at_most=None, platform=None, platform_properties=None,
                 runtime_limit_hours=None, minimum_free_gib=None):
    """Bind a completed native parent to an explicit finite extension."""
    from drying_simulation.restart import execute
    return execute(prepared_dir, output_dir, mode='native_continuation', parent_run=parent_run,
                   additional_duration_ps=additional_duration_ps,
                   stop_when_solvent_at_most=stop_when_solvent_at_most, platform=platform,
                   platform_properties=platform_properties, runtime_limit_hours=runtime_limit_hours,
                   minimum_free_gib=minimum_free_gib)


def migrate_run(prepared_dir, parent_run, output_dir, *, additional_duration_ps,
                lineage_id, seed, platform, stop_when_solvent_at_most=None,
                platform_properties=None, runtime_limit_hours=None, minimum_free_gib=None):
    """Explicit portable-state branch with a new lineage, seed and preflight."""
    from drying_simulation.restart import execute
    return execute(prepared_dir, output_dir, mode='portable_state_branch', parent_run=parent_run,
                   additional_duration_ps=additional_duration_ps, lineage_id=lineage_id, seed=seed,
                   stop_when_solvent_at_most=stop_when_solvent_at_most, platform=platform,
                   platform_properties=platform_properties, runtime_limit_hours=runtime_limit_hours,
                   minimum_free_gib=minimum_free_gib)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prepare_parser = sub.add_parser('prepare', help='Open a verified wet bundle without dynamics')
    prepare_parser.add_argument('input', type=Path)
    prepare_parser.add_argument('output', type=Path)
    prepare_parser.add_argument('--lineage-id', required=True)
    for action in ('run', 'resume', 'continue', 'migrate'):
        command = sub.add_parser(action)
        command.add_argument('input', type=Path)
        if action in ('continue', 'migrate'):
            command.add_argument('parent', type=Path)
            command.add_argument('--additional-duration-ps', type=float, required=True)
            command.add_argument('--stop-when-solvent-at-most', type=int)
        command.add_argument('output', type=Path)
        command.add_argument('--platform', choices=['Reference', 'CPU', 'CUDA', 'OpenCL'],
                             default='Reference' if action == 'run' else None, required=action == 'migrate')
        command.add_argument('--platform-property', action='append', default=[], metavar='NAME=VALUE')
        command.add_argument('--runtime-limit-hours', type=float)
        command.add_argument('--minimum-free-gib', type=float)
        if action == 'migrate':
            command.add_argument('--lineage-id', required=True)
            command.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        result = prepare_film(args.input, args.output, lineage_id=args.lineage_id)
    else:
        properties = {}
        for item in args.platform_property:
            if '=' not in item or not item.split('=', 1)[0]:
                parser.error('--platform-property must be NAME=VALUE')
            name, value = item.split('=', 1)
            if name in properties:
                parser.error('Duplicate platform property: ' + name)
            properties[name] = value
        options = {'platform': args.platform, 'platform_properties': properties or None,
                   'runtime_limit_hours': args.runtime_limit_hours, 'minimum_free_gib': args.minimum_free_gib}
        if args.action in ('run', 'resume'):
            result = (run_fresh if args.action == 'run' else run_resume)(args.input, args.output, **options)
        else:
            options.update(additional_duration_ps=args.additional_duration_ps,
                           stop_when_solvent_at_most=args.stop_when_solvent_at_most)
            if args.action == 'migrate':
                options.update(lineage_id=args.lineage_id, seed=args.seed)
            result = (continue_run if args.action == 'continue' else migrate_run)(
                args.input, args.parent, args.output, **options)
    print(json.dumps({'stage': result.get('stage'), 'status': result.get('status'),
                      'output': str(args.output), 'prepared_dir': result.get('prepared_dir')}))
    return 75 if str(result.get('status', '')).startswith('PAUSED_') else 0


if __name__ == '__main__':
    raise SystemExit(main())
