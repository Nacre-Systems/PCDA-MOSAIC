"""Finite-window structure descriptors; units nm and ps, without thermodynamic fits."""
import itertools
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.signal import correlate
from scipy.spatial import cKDTree


def geometry(positions, box, periodic_axes=(0, 1, 2)):
    x, box, axes = np.asarray(positions, float), np.asarray(box, float), tuple(periodic_axes)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError('positions must be a finite (atoms, 3) array')
    if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0):
        raise ValueError('box must contain three positive orthorhombic lengths')
    if len(set(axes)) != len(axes) or any(type(k) is not int or k not in (0, 1, 2) for k in axes):
        raise ValueError('periodic_axes must be distinct axes chosen from 0, 1, 2')
    return x, box, axes


def minimum_image(delta, box, periodic_axes=(0, 1, 2)):
    delta = np.array(delta, dtype=float, copy=True)
    for k in periodic_axes:
        delta[..., k] -= box[k] * np.rint(delta[..., k] / box[k])
    return delta


def contact_pairs(positions, box, cutoff_nm, owners, periodic_axes=(0, 1, 2)):
    """Count each molecule pair once, independent of atom contacts or images."""
    x, box, axes = geometry(positions, box, periodic_axes)
    owners = list(owners)
    if len(owners) != len(x) or any(not isinstance(o, str) or not o for o in owners):
        raise ValueError('each selected atom needs an explicit molecule identity')
    if not np.isfinite(cutoff_nm) or cutoff_nm <= 0:
        raise ValueError('contact cutoff must be positive and finite')
    if not len(x):
        return set()
    x = x.copy()
    for k in axes:
        x[:, k] %= box[k]
    shifts = [np.array(s) * box for s in itertools.product(*[(-1, 0, 1) if k in axes else (0,) for k in range(3)])]
    tree = cKDTree(np.concatenate([x + shift for shift in shifts]))
    result = set()
    for a, neighbors in enumerate(tree.query_ball_point(x, cutoff_nm)):
        for b in neighbors:
            b %= len(x)
            if owners[a] != owners[b]:
                result.add(tuple(sorted((owners[a], owners[b]))))
    return result


def graph_metrics(pairs, molecule_ids):
    ids = list(molecule_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('molecule identities must be nonempty and unique')
    neighbors, canonical = {m: set() for m in ids}, set()
    for a, b in pairs:
        if a == b or a not in neighbors or b not in neighbors:
            raise ValueError('contact pair references an unknown molecule or itself')
        canonical.add(tuple(sorted((a, b))))
        neighbors[a].add(b); neighbors[b].add(a)
    unseen, sizes = set(ids), []
    while unseen:
        queue, size = [unseen.pop()], 0
        while queue:
            current = queue.pop(); size += 1
            new = neighbors[current] & unseen
            unseen.difference_update(new); queue.extend(new)
        sizes.append(size)
    n = len(ids)
    monomers = sum(not neighbors[m] for m in ids)
    possible = n * (n - 1) // 2
    return {'contact_pair_count': len(canonical), 'contact_pair_fraction': len(canonical) / possible if possible else None,
            'largest_cluster': max(sizes), 'largest_cluster_fraction': max(sizes) / n,
            'monomer_count': monomers, 'monomer_fraction': monomers / n, 'cluster_sizes': sorted(sizes, reverse=True)}


def series_segments(times, lineage_ids):
    t, ids = np.asarray(times, float), list(lineage_ids)
    if t.ndim != 1 or not len(t) or len(ids) != len(t) or not np.isfinite(t).all():
        raise ValueError('finite frame times and matching lineage_ids are required')
    if any(not isinstance(s, str) or not s for s in ids):
        raise ValueError('lineage IDs must be nonempty strings')
    starts = [0] + [i for i in range(1, len(t)) if ids[i] != ids[i - 1]]
    labels = [ids[i] for i in starts]
    if len(set(labels)) != len(labels):
        raise ValueError('a lineage may not reappear after another branch')
    segments = [np.arange(a, b) for a, b in zip(starts, starts[1:] + [len(t)])]
    if any(np.any(np.diff(t[s]) <= 0) for s in segments):
        raise ValueError('times must increase strictly within each lineage')
    return t, segments


def regular_spacing(times, lineage_ids):
    t, segments = series_segments(times, lineage_ids)
    spacings = np.concatenate([np.diff(t[s]) for s in segments])
    if not len(spacings):
        return None, segments
    dt = float(spacings[0])
    if not np.allclose(spacings, dt, rtol=1e-6, atol=1e-9):
        raise ValueError('regular sampling is required; no interpolation or resampling is performed')
    return dt, segments


def autocorrelation(values):
    """Historical normalized biased ACF; a constant series is undefined."""
    y = np.asarray(values, float)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError('a nonempty finite scalar series is required')
    centered = y - y.mean()
    denominator = np.dot(centered, centered)
    if denominator == 0:
        return [None] * len(y)
    return (correlate(centered, centered, mode='full', method='fft')[len(y) - 1:] / denominator).tolist()


def stationarity(times, values, block_size, permutations=999, seed=0):
    """Two chronological groups, permuting intact blocks; not equilibrium proof."""
    y = np.asarray(values, float)
    dt, _ = regular_spacing(times, ['one-series'] * len(times))
    if y.shape != (len(times),) or not np.isfinite(y).all():
        raise ValueError('values must match finite frame times')
    if type(block_size) is not int or block_size < 1 or len(y) % block_size:
        raise ValueError('block_size must divide the series without dropping frames')
    count = len(y) // block_size
    if count < 4 or count % 2 or type(permutations) is not int or permutations < 1:
        raise ValueError('at least four blocks, an even block count, and positive permutations are required')
    blocks = y.reshape(count, block_size)
    grid = np.unique(np.quantile(y, np.linspace(0, 1, 101)))
    def statistic(order):
        a, b = blocks[order].reshape(2, -1)
        return np.array([abs(a.mean() - b.mean()), abs(a.var() - b.var()),
                         np.max(abs((a[:, None] <= grid).mean(0) - (b[:, None] <= grid).mean(0)))])
    observed, rng, hits = statistic(np.arange(count)), np.random.default_rng(seed), np.zeros(3, int)
    for _ in range(permutations):
        hits += statistic(rng.permutation(count)) >= observed - 1e-12
    p = (hits + 1) / (permutations + 1)
    return {'block_size': block_size, 'block_duration_ps': float(block_size * dt), 'blocks': count,
            'permutations': permutations, 'seed': seed, 'mean_difference': float(observed[0]),
            'variance_difference': float(observed[1]), 'cdf_distance': float(observed[2]),
            'p_mean': float(p[0]), 'p_variance': float(p[1]), 'p_distribution': float(p[2]),
            'interpretation': 'Unadjusted exploratory block-permutation diagnostics; block choice is supplied, not inferred.'}


def load_bundle(sample, coordinates, topology):
    """Read complete selected-solute molecules; never guess atom names or counts."""
    meta = json.loads(Path(topology).read_text())
    if meta.get('schema_version') != 1 or any(meta.get(k) != sample[k] for k in ('sample_id', 'lineage_id')):
        raise ValueError('topology schema or sample/lineage identity mismatch')
    with np.load(coordinates, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    if not {'positions_nm', 'box_nm', 'time_ps', 'lineage_ids'} <= arrays.keys():
        raise ValueError('coordinate bundle is missing required arrays')
    x = arrays['positions_nm']
    if x.ndim != 3 or x.shape[2] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError('positions_nm must have finite (frames, atoms, 3) shape')
    if arrays['box_nm'].shape != (len(x), 3) or arrays['time_ps'].shape != (len(x),) or arrays['lineage_ids'].shape != (len(x),):
        raise ValueError('box, time and lineage arrays must match frame count')
    axes = tuple(meta['periodic_axes'])
    for frame, box in zip(x, arrays['box_nm']):
        geometry(frame, box, axes)
    series_segments(arrays['time_ps'], arrays['lineage_ids'].tolist())
    if meta.get('coordinate_convention') != 'molecules_unwrapped':
        raise ValueError('bundle must explicitly declare bonded-unwrapped molecule coordinates')
    if 'sample_identity' in meta:
        from workflow_config import sample_identity
        if meta['sample_identity'] != sample_identity(sample):
            raise ValueError('analysis bundle configuration identity mismatch')
    molecules = meta['molecules']
    if not molecules or len({m['id'] for m in molecules}) != len(molecules) or any(not isinstance(m['id'], str) or not m['id'] for m in molecules):
        raise ValueError('molecule IDs must be unique nonempty strings')
    species = {s['name']: s for s in sample['species'] if s['role'] == 'solute'}
    from openmm import app
    from workflow_config import template_path
    template_names = {name: [a.name for a in app.PDBFile(str(template_path(sample, definition, 'template_pdb'))).topology.atoms()]
                      for name, definition in species.items()}
    counts = Counter(m['species'] for m in molecules)
    if counts != Counter({name: s['count'] for name, s in species.items() if s['count']}):
        raise ValueError('bundle molecule counts must equal all configured solute counts')
    seen, owners, radii = [], [None] * x.shape[1], np.full(x.shape[1], np.nan)
    selections = {'contact': [], 'head': [], 'axis': []}
    for m in molecules:
        ix, names = m['atom_indices'], m['atom_names']
        if not ix or len(ix) != len(names) or len(set(names)) != len(names) or any(type(i) is not int or not 0 <= i < x.shape[1] for i in ix):
            raise ValueError('each molecule needs valid unique atom names and indices')
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError('atom names must be nonempty strings')
        if names != template_names[m['species']]:
            raise ValueError('each molecule must include the complete ordered template atom list')
        seen.extend(ix)
        mapping = dict(zip(names, ix))
        for key in selections:
            selected = species[m['species']]['selections'].get(key, [])
            if not selected or len(set(selected)) != len(selected) or any(name not in mapping for name in selected):
                raise ValueError(f'explicit valid {key} atom selection is required for every solute')
            if key == 'axis' and len(selected) != 2:
                raise ValueError('axis selection must contain exactly two endpoint atoms')
            selections[key].append([mapping[name] for name in selected])
        for i in ix:
            owners[i] = m['id']
        if 'radii_nm' in m:
            values = np.asarray(m['radii_nm'], float)
            if values.shape != (len(ix),) or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError('explicit radii must be finite positive values for every atom')
            radii[ix] = values
    if sorted(seen) != list(range(x.shape[1])):
        raise ValueError('molecules must partition all atoms exactly once, without partial or duplicate mappings')
    if 'solvent_count' in arrays:
        count = arrays['solvent_count']
        if count.shape != (len(x),) or not np.issubdtype(count.dtype, np.integer) or np.any(count < 0):
            raise ValueError('solvent_count must contain nonnegative integers per frame')
    return arrays | {'metadata': meta, 'molecule_ids': [m['id'] for m in molecules], 'owners': owners,
                     'radii_nm': radii, 'selections': selections, 'periodic_axes': axes}


def frame_metrics(bundle, index, analysis):
    x, box = bundle['positions_nm'][index], bundle['box_nm'][index]
    ids, selections, periodic = bundle['molecule_ids'], bundle['selections'], bundle['periodic_axes']
    contacts = {}
    for key, cutoff in [('contact', 'contact_cutoff_nm'), ('head', 'head_contact_cutoff_nm')]:
        selected = np.concatenate(selections[key])
        contacts[key] = contact_pairs(x[selected], box, analysis[cutoff], [bundle['owners'][i] for i in selected], periodic)
    endpoints = np.asarray(selections['axis'])
    # Molecules are bonded-unwrapped; folding long endpoint vectors changes orientation.
    delta = x[endpoints[:, 1]] - x[endpoints[:, 0]]
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError('axis endpoints coincide; orientation is undefined')
    axes = delta / lengths[:, None]
    lookup = {m: i for i, m in enumerate(ids)}
    dots = [float(axes[lookup[a]] @ axes[lookup[b]]) for a, b in contacts['contact']]
    head_molecules = {m for pair in contacts['head'] for m in pair}
    result = graph_metrics(contacts['contact'], ids) | {
        'sample_id': bundle['metadata']['sample_id'], 'lineage_id': str(bundle['lineage_ids'][index]),
        'time_ps': float(bundle['time_ps'][index]), 'molecule_count': len(ids),
        'contact_pairs': [list(p) for p in sorted(contacts['contact'])],
        'head_pairs': [list(p) for p in sorted(contacts['head'])], 'head_pair_count': len(contacts['head']),
        'head_contact_fraction': len(head_molecules) / len(ids), 'head_coordination_mean': 2 * len(contacts['head']) / len(ids),
        'local_axis_P2': float(np.mean((3 * np.square(dots) - 1) / 2)) if dots else None,
        'global_axis_order': float(np.linalg.eigvalsh(1.5 * axes.T @ axes / len(ids) - .5 * np.eye(3))[-1])}
    if 'solvent_count' in bundle:
        result['solvent_count'] = int(bundle['solvent_count'][index])
        result['solvent_per_solute'] = result['solvent_count'] / len(ids)
    return result, axes
