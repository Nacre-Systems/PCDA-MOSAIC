"""Single-frame COOH exposure and sterically clear salt approaches in nm.

Preserve the SPADES dataset's spherical grids, row-vector convention and operation order.
Only x and y are periodic. Donor test poses always include the full salt.
"""

import ctypes as ct
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_KERNEL_SHA256 = "60c812c3cfe7deaede763763e5f3f95e08f4539eeee28c4d34c89dedf754eac1"
_RADII_NM = {1: 0.120, 6: 0.170, 8: 0.152}
_PROBE_NM = 0.14
TARGET_N_O_NM = 0.32


def _compile_kernel(tmp):
    """Load only a temporary build of the pinned source shipped with PCDA MOSAIC."""
    source = Path(__file__).resolve().with_name("vertical.cpp")
    if hashlib.sha256(source.read_bytes()).hexdigest() != _KERNEL_SHA256:
        raise ValueError("PCDA MOSAIC vertical.cpp does not match the SPADES path kernel")
    is_mac = sys.platform == "darwin"
    binary = tmp / ("paths.dylib" if is_mac else "paths.so")
    mode = "-dynamiclib" if is_mac else "-shared"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++11",
            "-O3",
            "-fPIC",
            mode,
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    paths = ct.CDLL(str(binary)).paths
    fp = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    ip = np.ctypeslib.ndpointer(np.int32, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    paths.argtypes = [ct.c_int, fp, fp, ct.c_int, fp, ct.c_int, fp, fp, ct.c_int, fp, fp, ip, ip]
    paths.restype = None
    return paths


def _sweep(kernel, xyz, box, floors, targets, outward, directions, poses):
    """Count clear vertical paths and return the first witness at each site."""
    nf, ns, ng, na = len(xyz), len(targets), len(directions), len(floors)
    shapes = [
        (xyz, (nf, 3)),
        (box, (3,)),
        (floors, (na, nf)),
        (targets, (ns, 3)),
        (outward, (ns, 3)),
        (directions, (ng, 3)),
        (poses, (ng, na, 3)),
    ]
    if any(a.shape != shape or not np.isfinite(a).all() for a, shape in shapes):
        raise ValueError("Invalid coordinates or dimensions for the path kernel")
    # The C++ neighbour bins assume every exclusion radius is below 0.5 nm.
    if (
        min(nf, ns, ng, na) < 1
        or min(box[:2]) <= 1
        or floors.min() < 0
        or floors.max() >= 0.5
        or max(nf * na, 3 * nf, 3 * ng * na, 3 * ns, 4 * float(box[0]) * float(box[1]))
        > np.iinfo(np.int32).max
    ):
        raise ValueError("Dimensions or distance floors outside kernel bounds")
    counts = np.zeros(ns, np.int32)
    first = counts.copy()
    kernel(
        nf,
        xyz,
        box,
        na,
        np.ascontiguousarray(floors**2),
        ns,
        targets,
        outward,
        ng,
        directions,
        poses,
        counts,
        first,
    )
    if (
        not np.array_equal(counts > 0, first >= 0)
        or np.any(first >= ng)
        or np.any(counts > ng)
        or np.any(counts < 0)
    ):
        raise ValueError("Inconsistent vertical path witnesses")
    return counts, first


def _image(v, box):
    v = v.copy()
    v[..., :2] -= np.rint(v[..., :2] / box[:2]) * box[:2]
    return v


def _sphere(n, upper):
    k = np.arange(n)
    z = (k + 0.5) / n if upper else 1 - 2 * (k + 0.5) / n
    az = k * (np.pi * (3 - np.sqrt(5)))
    r = np.sqrt(1 - z * z)
    return np.column_stack([r * np.cos(az), r * np.sin(az), z])


def _axis(v):
    u = v / np.linalg.norm(v)
    basis = np.eye(3)[np.argmin(abs(u))]
    b = basis - u * (basis @ u)
    b /= np.linalg.norm(b)
    return u, b, np.cross(u, b)


def _matrix(first, end, phi):
    u, v, w = _axis(first)
    a, b, c = _axis(end)
    return np.array([u, v, w]).T @ np.stack(
        [
            a,
            np.cos(phi) * b + np.sin(phi) * c,
            -np.sin(phi) * b + np.cos(phi) * c,
        ]
    )


def _sasa(xyz, elements, acids, box):
    """Whole-acid accessible area in nm², columns for 960 and 3,840 points."""
    radii = np.array([_RADII_NM[int(e)] + _PROBE_NM for e in elements])
    n1, n2 = 960, 3840
    points = np.vstack([_sphere(n1, False), _sphere(n2, False)])
    area = np.zeros((len(acids), 2))
    for i, group in enumerate(acids):
        for a in group:
            # Both grids use the same set of overlapping, minimum-image neighbours.
            delta = _image(xyz - xyz[a], box)
            d2 = (delta * delta).sum(axis=1)
            nearby = d2 < (radii[a] + radii) ** 2
            nearby[a] = False
            limit = (d2[nearby] + radii[a] ** 2 - radii[nearby] ** 2) / (2 * radii[a])
            free = (points @ delta[nearby].T <= limit).all(axis=1)
            area[i] += 4 * np.pi * radii[a] ** 2 * np.array([free[:n1].mean(), free[n1:].mean()])
    return area


def _exposed(area_nm2):
    return area_nm2 > 0.10


def _bank(probe, n, hydrogen):
    """Enumerate donor, direction and axial roll in the original priority order."""
    xyz = np.array(probe["xyz_nm"])
    directions = np.vstack([[0.0, 0.0, 1.0], _sphere(32, True)])
    atoms = np.arange(len(xyz))
    order = np.r_[n, atoms[atoms != n]]
    poses, dirs, keys = [], [], []
    for h in hydrogen:
        for j, u in enumerate(directions):
            for roll in range(8):
                mat = _matrix(xyz[h] - xyz[n], -u, roll * np.pi / 4)
                pose = TARGET_N_O_NM * u + (xyz - xyz[n]) @ mat
                poses.append(pose[order])
                dirs.append(u)
                keys.append((h, j, roll * 45))
    return order, np.array(poses), np.array(dirs), keys


def _check_witness(pose, oxygen, h, floors, box, xyz):
    """Check the reported path independently by clipped point-to-ray distance."""
    dx = _image(xyz - oxygen, box)
    possible = (np.abs(dx[:, :2]) <= np.abs(pose[:, :2]).max(axis=0) + 0.501).all(axis=1)
    q = _image(pose[:, None] - dx[None, possible, :], box)
    q[:, :, 2] = np.maximum(q[:, :, 2], 0)
    margin = float((np.linalg.norm(q, axis=2) - np.sqrt(floors[:, possible] ** 2)).min())
    v, w = pose[0] - pose[h], -pose[h]
    angle = float(
        np.degrees(np.arccos(np.clip((v @ w) / np.linalg.norm(v) / np.linalg.norm(w), -1, 1)))
    )
    if not (
        margin >= -1e-12
        and abs(np.linalg.norm(pose[0]) - TARGET_N_O_NM) < 1e-12
        and angle >= 179.9999
    ):
        raise ValueError("Invalid witness clearance, distance or alignment")
    return margin, angle


def _film_donors(oh, oxygen, hydrogen, box):
    """Rows are target carbonyl O atoms. Columns are other repeats' OH groups."""
    donor_h = _image(oh - hydrogen, box)
    oh_to_o = _image(oxygen[:, None] - oh, box)
    h_to_o = _image(oxygen[:, None] - hydrogen, box)
    cos = (h_to_o * donor_h).sum(axis=2) / (
        np.linalg.norm(donor_h, axis=1) * np.linalg.norm(h_to_o, axis=2)
    )
    return (
        (np.linalg.norm(oh_to_o, axis=2) <= 0.35)
        & (cos <= np.cos(np.deg2rad(150)))
        & ~np.eye(len(oxygen), dtype=bool)
    )
