"""Convert saved coordinate frames into an analysis bundle without campaign paths."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from openmm import app
from workflow_config import load_sample, sample_identity, template_path, write_json
from wet_analysis.core import load_bundle, series_segments, geometry, minimum_image


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export_bundle(sample, structure, frames, output, periodic_axes=(0, 1, 2), radii_by_element=None):
    """Keep original solute residue/atom identities while solvent molecules disappear."""
    output, structure = Path(output), Path(structure)
    if output.exists():
        raise FileExistsError(output)
    current_identity = sample_identity(sample)
    expected_identity, expected_manifest_hash = current_identity, None
    expected_run_identity = None
    manifest_path = structure.with_name('manifest.json')
    manifest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get('sample_id') != sample['sample_id'] or manifest.get('lineage_id') != sample['lineage_id']
                or manifest.get('sample_identity') != current_identity):
            raise ValueError('structure manifest sample/lineage/configuration identity mismatch')
        if manifest.get('hashes', {}).get(structure.name) != digest(structure):
            raise ValueError('structure hash differs from its manifest')
        if manifest.get('stage') == 'wet_endpoint':
            expected_identity = manifest['input_sample_identity']
            expected_manifest_hash = manifest['input_manifest_sha256']
            # Different protocols can start from identical samples and prepared files.
            expected_run_identity = hashlib.sha256(json.dumps(manifest['run_identity'], sort_keys=True,
                separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        elif manifest.get('stage') in ('wet_prepared', 'drying_prepared'):
            expected_manifest_hash = digest(manifest_path)
        else:
            raise ValueError('unsupported structure manifest stage')
    topology = app.PDBxFile(str(structure)).topology
    residues = list(topology.residues())
    species = {s['name']: s for s in sample['species']}
    template_topologies = {name: app.PDBFile(str(template_path(sample, s, 'template_pdb'))).topology
                           for name, s in species.items()}
    templates = {name: [a.name for a in top.atoms()] for name, top in template_topologies.items()}
    counts = {name: 0 for name in species}
    selected, molecules, original_molecules = [], [], []
    for residue in residues:
        if residue.name not in species:
            raise ValueError('structure contains a species absent from the sample')
        atoms = list(residue.atoms())
        if [a.name for a in atoms] != templates[residue.name]:
            raise ValueError('structure contains a partial or reordered molecular template')
        counts[residue.name] += 1
        original_molecules.append(([a.index for a in atoms], species[residue.name]['role']))
        if species[residue.name]['role'] == 'solute':
            m = {'id': str(residue.index), 'species': residue.name,
                 'atom_indices': list(range(len(selected), len(selected) + len(atoms))),
                 'atom_names': [a.name for a in atoms]}
            if radii_by_element is not None:
                try:
                    m['radii_nm'] = [radii_by_element[a.element.symbol] for a in atoms]
                except (KeyError, AttributeError) as exc:
                    raise ValueError('explicit element radii must cover every solute atom') from exc
            m['bonds'] = [[m['atom_indices'][a.index], m['atom_indices'][b.index]]
                          for a, b in template_topologies[residue.name].bonds()]
            molecules.append(m)
            selected.extend(a.index for a in atoms)
    if counts != {name: s['count'] for name, s in species.items()}:
        raise ValueError('original structure molecule counts differ from the sample')
    rows, boxes, times, branches, solvent, sources = [], [], [], [], [], []
    for coordinate in map(Path, frames):
        metadata_path = coordinate.with_name('metadata.json')
        metadata = json.loads(metadata_path.read_text())
        if metadata.get('sample_id') != sample['sample_id'] or metadata.get('lineage_id') != sample['lineage_id']:
            raise ValueError('each frame needs matching sample_id and an explicit lineage_id')
        expected_hash = metadata.get('hashes', {}).get('coordinates.npz')
        if not isinstance(expected_hash, str) or expected_hash != digest(coordinate):
            raise ValueError('saved coordinate hash is missing or does not match metadata')
        identity = metadata.get('identity', metadata)
        if identity.get('sample_identity') != expected_identity:
            raise ValueError('saved frame configuration identity differs from its source structure manifest')
        if expected_manifest_hash is not None and identity.get('input_manifest_sha256') != expected_manifest_hash:
            raise ValueError('saved frame input manifest identity differs from the supplied structure provenance')
        if expected_run_identity is not None and metadata.get('run_identity_sha256') != expected_run_identity:
            raise ValueError('saved frame run identity differs from the supplied protocol endpoint')
        with np.load(coordinate, allow_pickle=False) as data:
            x = np.asarray(data['positions_nm'], float)
            box = np.asarray(data['box_vectors_nm'], float)
            source = data['source_atom_indices'] if 'source_atom_indices' in data else np.arange(len(x))
            time = float(data['time_ps'])
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            raise ValueError('saved positions must be finite (atoms, 3) coordinates')
        if source.shape != (len(x),) or not np.issubdtype(source.dtype, np.integer) or len(set(source.tolist())) != len(source) or np.any(source < 0) or np.any(source >= topology.getNumAtoms()):
            raise ValueError('source_atom_indices must uniquely map every retained atom to the original structure')
        if box.shape != (3, 3) or not np.allclose(box, np.diag(np.diag(box)), rtol=0, atol=1e-10):
            raise ValueError('only orthorhombic frame boxes are supported')
        if 'time_ps' in metadata and not np.isclose(time, metadata['time_ps'], rtol=0, atol=1e-7):
            raise ValueError('frame time differs from metadata')
        lookup = {int(original): i for i, original in enumerate(source)}
        retained = set(lookup)
        remaining = 0
        for atom_indices, role in original_molecules:
            present = sum(i in retained for i in atom_indices)
            if present not in (0, len(atom_indices)) or (role == 'solute' and present == 0):
                raise ValueError('frame contains a partial molecule or a missing protected solute')
            remaining += int(role == 'solvent' and present > 0)
        if 'solvent_remaining' in metadata and metadata['solvent_remaining'] != remaining:
            raise ValueError('solvent count disagrees with retained whole molecules')
        rows.append(unwrap_molecules(x[[lookup[i] for i in selected]], np.diag(box), molecules, periodic_axes))
        boxes.append(np.diag(box)); times.append(time); branches.append(metadata['lineage_id']); solvent.append(remaining)
        sources.append({'coordinates': coordinate.name, 'coordinates_sha256': digest(coordinate),
                        'metadata_sha256': digest(metadata_path), 'lineage_id': metadata['lineage_id'], 'time_ps': time})
    if not rows:
        raise ValueError('at least one saved frame is required')
    series_segments(times, branches)
    meta = {'schema_version': 1, 'sample_id': sample['sample_id'], 'lineage_id': sample['lineage_id'],
            'sample_identity': sample_identity(sample), 'coordinate_convention': 'molecules_unwrapped', 'periodic_axes': list(periodic_axes), 'molecules': molecules,
            'structure_sha256': digest(structure), 'source_manifest_sha256': digest(manifest_path) if manifest else None,
            'source_sample_identity': expected_identity, 'frames': sources,
            'occlusion_scope': 'complete solute molecules only; solvent atoms are excluded'}
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'coordinates.npz', positions_nm=np.array(rows), box_nm=np.array(boxes),
                        time_ps=np.array(times), lineage_ids=np.array(branches), solvent_count=np.array(solvent))
    write_json(output / 'topology.json', meta)
    load_bundle(sample, output / 'coordinates.npz', output / 'topology.json')
    return output


def unwrap_molecules(positions, box, molecules, periodic_axes):
    """Reconstruct each bonded molecule, preserving axes longer than half a box."""
    x, box, periodic = geometry(positions, box, periodic_axes)
    result = x.copy()
    for molecule in molecules:
        neighbors = {i: [] for i in molecule['atom_indices']}
        for a, b in molecule['bonds']:
            neighbors[a].append(b); neighbors[b].append(a)
        root = molecule['atom_indices'][0]
        seen, queue = {root}, [root]
        while queue:
            a = queue.pop()
            for b in neighbors[a]:
                step = minimum_image(x[b] - x[a], box, periodic)
                if periodic and np.linalg.norm(step) >= .5 * min(box[k] for k in periodic):
                    raise ValueError('bond displacement is too long for unambiguous nearest-image unwrapping')
                candidate = result[a] + step
                if b in seen:
                    if not np.allclose(result[b], candidate, rtol=0, atol=1e-6):
                        raise ValueError('inconsistent periodic bond cycle')
                else:
                    result[b] = candidate
                    seen.add(b); queue.append(b)
        if len(seen) != len(neighbors):
            raise ValueError('each analyzed molecule must have a connected template bond graph')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', required=True)
    parser.add_argument('--structure', required=True, help='Original, complete prepared structure.cif')
    parser.add_argument('--frames', nargs='+', required=True, help='Saved coordinates.npz files, in chronological lineage order')
    parser.add_argument('--output', required=True, help='New directory')
    parser.add_argument('--periodic-axes', type=int, nargs='*', default=[0, 1, 2])
    parser.add_argument('--radii', help='JSON object mapping element symbols to radii in nm; required for exposure')
    args = parser.parse_args()
    sample = load_sample(args.sample)
    radii = json.loads(Path(args.radii).read_text()) if args.radii else sample['analysis'].get('radii_nm_by_element')
    export_bundle(sample, args.structure, args.frames, args.output, tuple(args.periodic_axes), radii)


if __name__ == '__main__':
    main()
