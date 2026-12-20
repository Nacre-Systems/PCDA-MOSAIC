"""Report wet-state descriptors and optional block diagnostics from explicit inputs."""
import argparse
import json
from pathlib import Path
from workflow_config import load_sample, sample_identity
from wet_analysis.core import autocorrelation, frame_metrics, load_bundle, regular_spacing, series_segments, stationarity
from wet_analysis.export import digest


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    for name in ('sample', 'coordinates', 'topology', 'output'):
        parser.add_argument('--' + name, required=True)
    return parser


def input_record(args, sample):
    return {'schema_version': 1, 'sample_id': sample['sample_id'], 'lineage_id': sample['lineage_id'],
            'sample_identity': sample_identity(sample), 'analysis': sample['analysis'],
            'coordinates_sha256': digest(args.coordinates), 'topology_sha256': digest(args.topology)}


def write_new_json(path, data):
    encoded = json.dumps(data, indent=2, allow_nan=False) + '\n'
    with Path(path).open('x') as stream:
        stream.write(encoded)


def main():
    parser = arguments(__doc__)
    parser.add_argument('--block-size', type=int, help='Frames per intact block; at least four even blocks per lineage')
    parser.add_argument('--permutations', type=int, default=999)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    sample = load_sample(args.sample)
    bundle = load_bundle(sample, args.coordinates, args.topology)
    rows = [frame_metrics(bundle, i, sample['analysis'])[0] for i in range(len(bundle['time_ps']))]
    _, segments = series_segments(bundle['time_ps'], bundle['lineage_ids'].tolist())
    diagnostics = []
    for segment in segments:
        label = str(bundle['lineage_ids'][segment[0]])
        times = bundle['time_ps'][segment]
        for measure in ('contact_pair_count', 'largest_cluster', 'monomer_count', 'head_pair_count'):
            values = [rows[i][measure] for i in segment]
            record = {'lineage_id': label, 'measure': measure}
            try:
                dt, _ = regular_spacing(times, [label] * len(segment))
                record.update({'spacing_ps': dt, 'acf': autocorrelation(values),
                               'acf_status': 'constant_undefined' if min(values) == max(values) else 'computed'})
                if args.block_size is not None:
                    record['stationarity'] = stationarity(times, values, args.block_size, args.permutations, args.seed)
            except ValueError as exc:
                record['diagnostic_status'] = str(exc)
            diagnostics.append(record)
    write_new_json(args.output, input_record(args, sample) | {'stage': 'wet_analysis', 'frames': rows,
        'diagnostics': diagnostics, 'interpretation': 'Finite-window descriptors; stationarity diagnostics do not establish equilibrium.'})


if __name__ == '__main__':
    main()
