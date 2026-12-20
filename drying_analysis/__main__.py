"""Report saved-frame drying structure, exposure and bounded memory crossings."""
from itertools import combinations
from pathlib import Path
import numpy as np
from workflow_config import load_sample
from wet_analysis.core import frame_metrics, load_bundle
from wet_analysis.__main__ import arguments, input_record, write_new_json
from drying_analysis.core import first_crossing, head_surface, memory_curves


def main():
    args = arguments(__doc__).parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    sample = load_sample(args.sample)
    bundle = load_bundle(sample, args.coordinates, args.topology)
    settings = sample['analysis']
    pair_order = [tuple(sorted(pair)) for pair in combinations(bundle['molecule_ids'], 2)]
    rows, directions, contacts, exposures = [], [], [], []
    has_radii = np.isfinite(bundle['radii_nm']).all()
    for i in range(len(bundle['time_ps'])):
        row, axes = frame_metrics(bundle, i, settings)
        directions.append(axes)
        present = {tuple(pair) for pair in row['head_pairs']}
        contacts.append([pair in present for pair in pair_order])
        if has_radii:
            heads = bundle['selections']['head']
            area, reference = head_surface(bundle['positions_nm'][i], bundle['radii_nm'], bundle['owners'],
                np.concatenate(heads), bundle['box_nm'][i], bundle['periodic_axes'], settings['probe_nm'], settings['surface_points'])
            cuts = np.cumsum([0] + [len(h) for h in heads])
            area = np.array([area[a:b].sum() for a, b in zip(cuts[:-1], cuts[1:])])
            reference = np.array([reference[a:b].sum() for a, b in zip(cuts[:-1], cuts[1:])])
            if np.any(reference <= 0):
                raise ValueError('head reference area is zero; exposure fraction is undefined')
            exposures.append(area / reference)
            row.update({'per_molecule_head_area_nm2': area.tolist(), 'per_molecule_reference_area_nm2': reference.tolist(),
                        'head_exposure_fraction': float(area.sum() / reference.sum())})
        rows.append(row)
    try:
        curves = memory_curves(bundle['time_ps'], bundle['lineage_ids'].tolist(), np.array(contacts, bool),
                               np.array(directions), np.array(exposures) if has_radii else None, settings['max_lag_fraction'])
        crossings = {measure: first_crossing([r['lag_ps'] for r in curves], [r[measure] for r in curves])
                     for measure in ('contact', 'sampled_continuous', 'orientation', 'exposure')}
        memory_status = 'computed'
    except ValueError as exc:
        curves, crossings, memory_status = [], {}, str(exc)
    write_new_json(args.output, input_record(args, sample) | {'stage': 'drying_analysis', 'frames': rows,
        'molecule_ids': bundle['molecule_ids'], 'pair_order': [list(pair) for pair in pair_order],
        'exposure_status': 'solute_only_occlusion' if has_radii else 'not_computed_missing_explicit_radii',
        'memory_status': memory_status, 'memory_curves': curves, 'crossings': crossings,
        'interpretation': 'Laboratory-frame P2 and saved-frame contact memory. Continuous means continuous at saved frames only. Crossings are descriptive brackets, not fitted relaxation rates or solvent-memory causality.'})


if __name__ == '__main__':
    main()
