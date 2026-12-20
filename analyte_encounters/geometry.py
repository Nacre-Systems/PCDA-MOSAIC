"""Exact rigid translation of a salt against an unchanging slab. All lengths in nm."""

from itertools import pairwise, product

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from ._common import require

INF = float("inf")


class Slab:
    """A frozen film with lateral periodicity, open z and mapped acid oxygens."""

    def __init__(self, xyz, box, mass, sigma, ledger, sites):
        self.xy = np.array(box[:2])
        require(
            self.xy.shape == (2,) and np.isfinite(self.xy).all() and np.all(self.xy > 0),
            "Lateral cell dimensions",
        )
        require(
            xyz.shape == (len(mass), 3) and len(mass) == len(sigma) == len(ledger),
            "Slab atom counts",
        )
        self.xyz = xyz.copy()
        self.xyz[:, :2] %= self.xy
        self.mass = mass
        self.sigma = sigma
        self.ledger = ledger
        self.sites = {}
        for site in sites:
            for role in ("hydroxyl", "carbonyl"):
                self.sites[site[role + "_O0"]] = (site, role)
        self.is_acid = np.zeros(len(mass), dtype=bool)
        self.is_acid[list(self.sites)] = True
        self.bottom = self.xyz[:, 2].min()
        self.periodic = cKDTree(self.xyz, boxsize=[*self.xy, 0.0])
        offsets = ([i * self.xy[0], j * self.xy[1], 0.0] for i, j in product((-1, 0, 1), repeat=2))
        self.tiled = cKDTree(np.vstack([self.xyz + offset for offset in offsets]))

    def candidates(self, pose, direction, start, length, radius, verify=False):
        mid = pose + direction * (start + length / 2)
        mid[:, :2] %= self.xy
        broad = length / 2 + radius + 1e-10
        require(broad < self.xy.min() / 2, "Search interval exceeds minimum image range")
        tree = self.periodic if verify else self.tiled
        neighbors = tree.query_ball_point(mid, broad)
        counts = [len(x) for x in neighbors]
        if sum(counts) == 0:
            return None
        j = np.concatenate([x for x in neighbors if len(x)]).astype(int)
        i = np.repeat(np.arange(len(pose)), counts)
        rel = mid[i] - tree.data[j]
        if verify:
            rel[:, :2] -= self.xy * np.rint(rel[:, :2] / self.xy)
        return i, j % len(self.mass), rel - direction * length / 2


def sphere_roots(rel, direction, radii):
    axis = -(rel @ direction)
    perp = rel + axis[:, None] * direction
    h2 = radii**2 - np.einsum("ij,ij->i", perp, perp)
    half = np.sqrt(np.maximum(h2, 0.0))
    return h2, axis - half, axis + half


def best_angle(n_minus_o, direction, nh, lo, hi):
    # The cosine between N→H and H→O has at most one isolated stationary point.
    u = nh / np.linalg.norm(nh)
    w = -n_minus_o - nh
    a, b, c, e = u @ w, u @ direction, w @ w, w @ direction
    candidates = [lo, hi]
    den = b * e - a
    if den != 0.0:
        t = (b * c - a * e) / den
        if lo < t < hi:
            candidates.append(t)

    def cosine(t):
        v = w - t * direction
        return float((u @ v) / np.linalg.norm(v))

    t = max(candidates, key=cosine)
    v = w - t * direction
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), -u @ v))

    # A second criterion independently maximizes the concave distance to the cone boundary.
    def loss(z):
        v = w - z * direction
        return np.cos(np.pi / 6) * np.linalg.norm(v) - u @ v

    min_loss = min(loss(lo), loss(hi))
    if hi > lo:
        min_loss = min(
            min_loss,
            minimize_scalar(loss, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13}).fun,
        )
    if abs(min_loss) > 1e-12:
        require((min_loss < 0) == (angle >= 150.0), "Directional cone mismatch")
    return float(angle), float(t)


def scan(slab, pose, direction, template, component):
    """Return cation and counterion first hits, terminal travel, blocker and site visits.

    Test every candidate interval analytically. A strict steric violation ends
    the ray, with equality still eligible for contact scoring.
    """
    require(
        direction.shape == (3,) and direction[2] < 0 and abs(np.linalg.norm(direction) - 1) < 1e-12,
        "Expected a downward unit vector",
    )
    require(
        pose.shape == (len(template["mass_Da"]), 3) and np.isfinite(pose).all(), "Invalid salt pose"
    )
    mass, sigma = np.asarray(template["mass_Da"]), np.asarray(template["sigma_nm"])
    cats = component["cations"]
    component_of = np.full(len(pose), -1)
    donor_index = np.full(len(pose), -1)
    for k, cat in enumerate(cats):
        component_of[cat["heavy0"]] = k
        donor_index[cat["protonated_N0"]] = k
    counter = component["counter"]
    component_of[counter] = len(cats)
    require(
        (mass[counter] > 2).all() and (component_of[mass > 2] >= 0).all(),
        "Unmapped heavy component",
    )
    max_radius = max(0.40, 0.35 * (sigma.max() + slab.sigma.max()))
    exit_length = (
        pose[(component_of >= 0) & (component_of < len(cats)), 2].max() - slab.bottom + 1.0
    ) / -direction[2]
    require(np.isfinite(exit_length) and exit_length > 0, "Invalid exit distance")
    first = np.full(len(cats) + 1, INF)
    contacts = {}
    stop = exit_length
    blocker = None
    start = 0.0
    while start < exit_length:
        length = min(1.0, exit_length - start)
        pairs = slab.candidates(pose, direction, start, length, max_radius)
        if pairs is not None:
            i, j, rel = pairs
            heavy = (mass[i] > 2) & (slab.mass[j] > 2)
            floor = np.maximum(0.35 * (sigma[i] + slab.sigma[j]), 0.25 * heavy)
            h2, en, ex = sphere_roots(rel, direction, floor)
            collision = np.flatnonzero((h2 > 0) & (ex > 0) & (en < length))
            accessible = length
            if collision.size:
                k = collision[np.argmin(en[collision])]
                accessible = float(np.clip(en[k], 0.0, length))
                stop = start + accessible
                blocker = (int(i[k]), int(j[k]), float(floor[k]))
            h2, en, ex = sphere_roots(rel, direction, 0.40)
            hits = heavy & (h2 >= 0) & (ex >= 0) & (en <= accessible)
            np.minimum.at(first, component_of[i[hits]], start + np.maximum(0.0, en[hits]))
            acids = np.flatnonzero((donor_index[i] >= 0) & slab.is_acid[j])
            h2, en, ex = sphere_roots(rel[acids], direction, 0.35)
            for idx in np.flatnonzero((h2 >= 0) & (ex >= 0) & (en <= accessible)):
                k = acids[idx]
                lo, hi = max(0.0, en[idx]), min(accessible, ex[idx])
                n, oxygen = int(i[k]), int(j[k])
                site, role = slab.sites[oxygen]
                ci = int(donor_index[n])
                key = (ci, oxygen)
                near = np.linalg.norm(rel[k] + np.clip(-rel[k] @ direction, lo, hi) * direction)
                if key not in contacts:
                    contacts[key] = {
                        "cation": cats[ci]["label"],
                        "original_PCDA_id0": site["original_PCDA_id0"],
                        "chain_id1": site["chain1"],
                        "repeat1": site["repeat1"],
                        "oxygen_role": role,
                        "oxygen_map": int(slab.ledger[oxygen]["map"]),
                        "first_direct_nm": start + lo,
                        "closest_N_O_nm": near,
                        "best_angle_deg": None,
                        "directional": False,
                        "bonded_H0": None,
                        "witness_travel_nm": None,
                        "witness_N_O_nm": None,
                        "directional_by_10nm": False,
                    }
                w = contacts[key]
                w["closest_N_O_nm"] = min(w["closest_N_O_nm"], near)
                if role == "carbonyl":
                    for hydrogen in cats[ci]["hydrogens0"]:
                        angle, t = best_angle(rel[k], direction, pose[hydrogen] - pose[n], lo, hi)
                        if start + lo <= 10.0 and angle >= 150.0:
                            angle10 = (
                                angle
                                if start + t <= 10.0
                                else best_angle(
                                    rel[k],
                                    direction,
                                    pose[hydrogen] - pose[n],
                                    lo,
                                    min(hi, 10.0 - start),
                                )[0]
                            )
                            w["directional_by_10nm"] |= angle10 >= 150.0
                        if w["best_angle_deg"] is None or angle > w["best_angle_deg"]:
                            w.update(
                                best_angle_deg=angle,
                                directional=(angle >= 150.0),
                                bonded_H0=hydrogen,
                                witness_travel_nm=start + t,
                                witness_N_O_nm=np.linalg.norm(rel[k] + t * direction),
                            )
            if blocker is not None:
                break
        start += length
    return first, stop, blocker, contacts


def verify_segment(slab, pose, d, template, component, first, end, blocker, contacts):
    """Different interval division, periodic index, segment projection and closest-point decision."""
    m, s = np.asarray(template["mass_Da"]), np.asarray(template["sigma_nm"])
    owners = np.full(len(m), -1)
    donors = np.full(len(m), -1)
    for k, cat in enumerate(component["cations"]):
        owners[cat["heavy0"]] = k
        donors[cat["protonated_N0"]] = k
    owners[component["counter"]] = len(first) - 1
    minima = np.full(len(first), INF)
    site_keys = set()
    radius = max(0.40, 0.35 * (s.max() + slab.sigma.max()))
    # Different partition also tests cases that hit exactly at the first solver's stop.
    edges = np.linspace(0, end, max(1, int(np.ceil(end / 1.7))) + 1)
    for lo, hi in pairwise(edges):
        pairs = slab.candidates(pose, d, lo, hi - lo, radius, verify=True)
        if pairs is None:
            continue
        i, j, r = pairs
        u = np.clip(-r @ d, 0, hi - lo)
        dist = np.linalg.norm(r + u[:, None] * d, axis=1)
        heavy = (m[i] > 2) & (slab.mass[j] > 2)
        floor = np.maximum(0.25 * heavy, 0.35 * (s[i] + slab.sigma[j]))
        require(np.min(dist - floor) >= -1e-11, "Salt penetrated the steric floor")
        np.minimum.at(minima, owners[i[heavy]], dist[heavy])
        keep = (donors[i] >= 0) & slab.is_acid[j] & (dist <= 0.35)
        site_keys.update(zip(donors[i[keep]], j[keep]))
    require(np.array_equal(minima <= 0.4, np.isfinite(first)), "Independent hit check failed")
    require(site_keys == set(contacts), "Independent COOH check failed")
    for (ci, j), w in contacts.items():
        if w["best_angle_deg"] is None:
            continue
        cat = component["cations"][ci]
        loc = pose + d * w["witness_travel_nm"]
        n, h = loc[cat["protonated_N0"]], loc[w["bonded_H0"]]
        ox = slab.xyz[j].copy()
        ox[:2] -= slab.xy * np.rint((ox[:2] - n[:2]) / slab.xy)
        nh, oh = n - h, ox - h
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(nh, oh)), nh @ oh))
        require(
            abs(angle - w["best_angle_deg"]) < 1e-8 and np.linalg.norm(n - ox) <= 0.35 + 1e-12,
            "Inconsistent directional witness",
        )
    if blocker is not None:
        i, j, floor = blocker
        r = pose[i] + d * end - slab.xyz[j]
        r[:2] -= slab.xy * np.rint(r[:2] / slab.xy)
        require(
            abs(np.linalg.norm(r) - floor) < 1e-11 and r @ d < 0, "Inconsistent first obstruction"
        )
    else:
        # Independently test the translated endpoint. The last heavy atom
        # across all cations must just reach the plane 1 nm below the film.
        cation_heavy = m > 2
        cation_heavy[component["counter"]] = False
        terminal_z = pose[cation_heavy, 2] + d[2] * end
        require(
            abs(slab.xyz[:, 2].min() - terminal_z.max() - 1.0) < 1e-11,
            "Inconsistent unobstructed lower exit",
        )
