"""Fixed-topology PCDA reconstruction from saved Cartesian coordinates in nm."""

import numpy as np


def directed_quartets(c13_nm, c16_nm, lateral_lengths_nm):
    """Return ordered monomer IDs (row indices) and cumulative lateral images.

    Each group starts with the lowest unused ID. A link runs from the current
    C13 to the nearest unused C16. Only x and y are periodic. Exact distance
    ties resolve to the lower original ID. Input monomers must be whole.
    """
    c13, c16, box = (np.asarray(x, dtype=float) for x in (c13_nm, c16_nm, lateral_lengths_nm))
    if (
        c13.ndim != 2
        or c13.shape[1] != 3
        or c13.shape != c16.shape
        or not len(c13)
        or len(c13) % 4
        or box.shape != (2,)
        or not all(np.isfinite(x).all() for x in (c13, c16, box))
        or (box <= 0).any()
    ):
        raise ValueError(
            "Expected complete quartets, finite C13/C16 coordinates and positive xy lengths"
        )
    free = np.ones(len(c13), dtype=bool)
    ids = np.empty((len(c13) // 4, 4), dtype=int)
    images = np.zeros(ids.shape + (2,), dtype=int)
    for group, shifts in zip(ids, images):
        group[0] = np.flatnonzero(free)[0]
        free[group[0]] = False
        for i in range(1, 4):
            candidates = np.flatnonzero(free)
            delta = c16[candidates] - c13[group[i - 1]]
            offset = -np.rint(delta[:, :2] / box).astype(int)
            delta[:, :2] += offset * box
            nearest = np.linalg.norm(delta, axis=1).argmin()
            group[i] = candidates[nearest]
            shifts[i] = shifts[i - 1] + offset[nearest]
            free[group[i]] = False
    return ids, images


def rigid_fit(template_nm, target_nm, heavy):
    """Proper equal-weight fit using heavy atoms. Transform all template atoms.

    The mask excludes hydrogens, including caps with no parent coordinates.
    Corresponding rows must already share the same chemical atom order.
    """
    src, dst = np.asarray(template_nm, float), np.asarray(target_nm, float)
    heavy = np.asarray(heavy)
    if (
        src.ndim != 2
        or src.shape[1] != 3
        or src.shape != dst.shape
        or heavy.dtype != bool
        or heavy.shape != src.shape[:1]
        or heavy.sum() < 3
        or not np.isfinite(src).all()
        or not np.isfinite(dst[heavy]).all()
    ):
        raise ValueError("Expected aligned coordinates and a boolean heavy-atom mask")
    center, target = src[heavy].mean(axis=0), dst[heavy].mean(axis=0)
    u, singular, vh = np.linalg.svd((src[heavy] - center).T @ (dst[heavy] - target))
    if singular[1] <= np.finfo(float).eps * singular[0]:
        raise ValueError("Degenerate heavy-atom fit")
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    return (src - center) @ (u @ vh) + target


def placed_coordinates(fitted_nm, native_shift_nm, frame_shift_nm):
    """Apply saved per-chain translations in their original floating-point order."""
    fit, native, frame = (
        np.asarray(x, float) for x in (fitted_nm, native_shift_nm, frame_shift_nm)
    )
    if (
        fit.ndim != 3
        or fit.shape[2] != 3
        or not fit.shape[0]
        or not fit.shape[1]
        or native.shape != (fit.shape[0], 3)
        or frame.shape != native.shape
        or not all(np.isfinite(x).all() for x in (fit, native, frame))
    ):
        raise ValueError("Expected finite (chains, atoms, 3) fits and two (chains, 3) shifts")
    if np.any(np.linalg.norm(native, axis=1) > 2.0):
        raise ValueError("Native placement translation exceeds 2 nm")
    return fit + native[:, None, :] + frame[:, None, :]


def e_deviations(positions_nm, atom_maps):
    """Absolute deviation from E (degrees) for each of a tetramer's three links.

    The dihedral is C14–C13=C16–C15 across adjacent repeats. Input coordinates
    are whole chains with shape (chains, atoms, 3). Maps identify atom columns.
    """
    xyz = np.asarray(positions_nm, float)
    maps = list(atom_maps)
    if (
        xyz.ndim != 3
        or xyz.shape[1:] != (len(maps), 3)
        or len(set(maps)) != len(maps)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Expected finite whole chains and unique atom maps")
    result = []
    for offset in (100, 200, 300):
        a, b, c, d = [xyz[:, maps.index(offset + k)] for k in (26, 23, 125, 127)]
        u, v = np.cross(b - a, c - b), np.cross(c - b, d - c)
        if np.any(np.linalg.norm(u, axis=1) == 0) or np.any(np.linalg.norm(v, axis=1) == 0):
            raise ValueError("Undefined E dihedral")
        sine = np.linalg.norm(np.cross(u, v), axis=1)
        result.append(np.degrees(np.arctan2(sine, -np.sum(u * v, axis=1))))
    return np.stack(result, axis=1)
