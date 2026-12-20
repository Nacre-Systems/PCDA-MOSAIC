"""Saved-frame structural memory and solute-only surface exposure, without fits."""
import numpy as np
from wet_analysis.core import geometry, minimum_image, regular_spacing


def head_surface(positions, radii_nm, owners, head_indices, box, periodic_axes, probe_nm=.14, surface_points=960):
    """Shrake-Rupley area; reference retains same-molecule occlusion."""
    x, box, periodic = geometry(positions, box, periodic_axes)
    radii, owners, head = np.asarray(radii_nm, float), np.asarray(owners), np.asarray(head_indices)
    if radii.shape != (len(x),) or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError('explicit positive radius is required for every included atom')
    if owners.shape != (len(x),) or not np.isfinite(probe_nm) or probe_nm < 0:
        raise ValueError('owners must match atoms and probe radius must be finite and nonnegative')
    if head.ndim != 1 or not np.issubdtype(head.dtype, np.integer) or len(set(head.tolist())) != len(head) or np.any(head < 0) or np.any(head >= len(x)):
        raise ValueError('head indices must be unique valid atom indices')
    if type(surface_points) is not int or surface_points < 16:
        raise ValueError('at least 16 surface points are required')
    radii = radii + probe_nm
    # Nearest images suffice only when spheres cannot reach another periodic image.
    if periodic and 2 * radii.max() >= .5 * min(box[k] for k in periodic):
        raise ValueError('surface spheres are too large for the nearest-image box contract')
    k = np.arange(surface_points)
    z, phi = 1 - 2 * (k + .5) / surface_points, k * np.pi * (3 - np.sqrt(5))
    sphere = np.column_stack([np.sqrt(1 - z*z) * np.cos(phi), np.sqrt(1 - z*z) * np.sin(phi), z])
    area, reference = [], []
    for a in head:
        delta = minimum_image(x - x[a], box, periodic)
        near = np.linalg.norm(delta, axis=1) < radii[a] + radii
        near[a] = False
        occupied = np.sum((sphere[:, None, :] * radii[a] - delta[near]) ** 2, axis=2) < radii[near] ** 2
        own = owners[near] == owners[a]
        area.append(4 * np.pi * radii[a] ** 2 * np.mean(~occupied.any(axis=1)))
        reference.append(4 * np.pi * radii[a] ** 2 * np.mean(~occupied[:, own].any(axis=1)))
    return np.asarray(area), np.asarray(reference)


def memory_curves(times, lineage_ids, contacts, axes, exposure=None, max_lag_fraction=.5):
    """Origins remain within one contiguous lineage; irregular grids fail visibly."""
    dt, segments = regular_spacing(times, lineage_ids)
    h, u, n = np.asarray(contacts), np.asarray(axes, float), len(times)
    if h.ndim != 2 or h.shape[0] != n or h.dtype != np.bool_:
        raise ValueError('contacts must be a boolean (frames, unique molecule pairs) array')
    if u.ndim != 3 or u.shape[0] != n or u.shape[2] != 3 or not u.shape[1] or not np.isfinite(u).all() or not np.allclose(np.linalg.norm(u, axis=2), 1):
        raise ValueError('axes must be finite unit vectors with fixed molecule identity')
    if h.shape[1] != u.shape[1] * (u.shape[1] - 1) // 2:
        raise ValueError('contacts must enumerate every unique molecule pair in a stable order')
    if not np.isfinite(max_lag_fraction) or not 0 < max_lag_fraction <= 1:
        raise ValueError('max_lag_fraction must be in (0, 1]')
    e = None if exposure is None else np.asarray(exposure, float)
    if e is not None and (e.shape != u.shape[:2] or not np.isfinite(e).all()):
        raise ValueError('exposure must have finite fixed-identity (frames, molecules) shape')
    rows = []
    maximum = int((max(map(len, segments)) - 1) * max_lag_fraction)
    for lag in range(maximum + 1):
        starts = np.concatenate([s[:len(s) - lag] for s in segments if len(s) > lag])
        ends, denominator = starts + lag, int(h[starts].sum())
        intermittent = float((h[starts] & h[ends]).sum() / denominator) if denominator else None
        continuous = sum(np.logical_and.reduce(h[i:i + lag + 1]).sum() for i in starts)
        dot = np.clip(np.sum(u[starts] * u[ends], axis=2), -1, 1)
        pattern = None
        if e is not None:
            a, b = e[starts] - e[starts].mean(1, keepdims=True), e[ends] - e[ends].mean(1, keepdims=True)
            norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            valid = norm > 1e-12
            if valid.any():
                pattern = float(np.mean(np.sum(a[valid] * b[valid], axis=1) / norm[valid]))
        rows.append({'lag_ps': float(lag * (dt or 0)), 'origins': len(starts),
                     'initial_contact_observations': denominator, 'contact': intermittent,
                     'sampled_continuous': float(continuous / denominator) if denominator else None,
                     'orientation': float(np.mean((3 * dot ** 2 - 1) / 2)), 'exposure': pattern,
                     'random_pair_occupancy': float(h[ends].mean()) if h.shape[1] else None})
    return rows


def first_crossing(lags, values):
    """First sampled 1/e bracket; interpolation is descriptive, never a fitted rate."""
    t = np.asarray(lags, float)
    if t.ndim != 1 or len(t) != len(values) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0) or np.any(t < 0):
        raise ValueError('lags must be finite, nonnegative, strictly increasing and match values')
    empty = {'status': 'insufficient', 'estimate_ps': None, 'lower_ps': None, 'upper_ps': None, 'later_rebound': False}
    if not len(t) or t[0] != 0 or values[0] is None or not np.isfinite(values[0]) or values[0] <= np.exp(-1):
        return empty
    # Missing lag values can conceal an earlier crossing; do not bridge those gaps.
    if any(value is None or not np.isfinite(value) for value in values):
        return empty
    valid = [(float(a), float(b)) for a, b in zip(t, values)]
    if len(valid) < 2:
        return empty
    threshold = np.exp(-1)
    for i, (end, value) in enumerate(valid[1:], 1):
        if value <= threshold:
            start, previous = valid[i - 1]
            rebound = any(v > threshold for _, v in valid[i + 1:])
            estimate = None if start == 0 else start + (end - start) * (previous - threshold) / (previous - value)
            return {'status': 'below_resolution' if start == 0 else 'bracketed', 'estimate_ps': estimate,
                    'lower_ps': start, 'upper_ps': end, 'later_rebound': rebound}
    return empty | {'status': 'right_censored', 'lower_ps': valid[-1][0]}
