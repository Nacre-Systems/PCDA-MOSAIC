"""Rescore the saved approaches and reconstruct simultaneous directional contacts."""

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from ._common import DRUGS, FILMS, encode, read, require
from .geometry import Slab, scan, verify_segment


def state(draw, template, frame):
    box = frame["box"]
    q = np.array([float(draw[k]) for k in ("qx", "qy", "qz", "qw")])
    center = [
        float(draw["frac_x"]) * box[0],
        float(draw["frac_y"]) * box[1],
        float(draw["com_z_nm"]),
    ]
    pose = Rotation.from_quat(q).apply(template["xyz_nm"]) + center
    direction = np.array([float(draw[k]) for k in ("vx", "vy", "vz")])
    require(
        np.isfinite(direction).all()
        and direction[2] < 0
        and abs(np.linalg.norm(direction) - 0.50) < 1e-12,
        "Non-descending or invalid approach",
    )
    return pose, direction / np.linalg.norm(direction)


def witness(draw, row, template, component, frame, site):
    pose, direction = state(draw, template, frame)
    travel = float(row["witness_travel_nm"])
    xyz = pose + travel * direction
    cation = next(c for c in component["cations"] if c["label"] == row["cation"])
    n_index = cation["protonated_N0"]
    h_index = int(row["bonded_H0"])
    require(h_index in cation["hydrogens0"] and row["oxygen_role"] == "carbonyl", row["id"])
    o_index = site["carbonyl_O0"]
    atom = frame["ledger"][o_index]
    require(
        (atom["map"], atom["chain"], atom["repeat"], atom["parent_id0"])
        == (
            int(row["oxygen_map"]),
            int(row["chain_id1"]),
            int(row["repeat1"]),
            int(row["original_PCDA_id0"]),
        ),
        row["id"],
    )
    n, h = xyz[[n_index, h_index]]
    oxygen = frame["xyz"][o_index].copy()
    oxygen[:2] -= frame["box"][:2] * np.rint((oxygen[:2] - n[:2]) / frame["box"][:2])
    measured = float(np.linalg.norm(n - oxygen))
    nh, oh = n - h, oxygen - h
    angle = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(nh, oh)), nh @ oh)))
    # Boundary witnesses can move by a few floating point units on reconstruction.
    require(
        abs(measured - float(row["witness_N_O_nm"])) < 1e-11 and measured <= 0.35 + 1e-12, row["id"]
    )
    require(abs(angle - float(row["best_angle_deg"])) < 1e-8 and angle >= 150.0, row["id"])
    return {
        "id": row["id"],
        "cation": row["cation"],
        "template_N0": n_index,
        "template_H0": h_index,
        "film_O0": o_index,
        "original_PCDA_id0": int(atom["parent_id0"]),
        "chain_id1": int(atom["chain"]),
        "repeat1": int(atom["repeat"]),
        "oxygen_map": int(atom["map"]),
        "travel_nm": travel,
        "distance_nm": measured,
        "angle_deg": angle,
    }


def _baseline(enc, transforms, units, cations, contacts):
    """Recover the original per-bank offsets before comparing the 3,200-trial hashes."""
    expected = json.loads((enc / "baseline-sha256.json").read_bytes())
    files = {
        "encounters.csv": transforms,
        "encounter-results.csv": units,
        "cation-results.csv": cations,
        "mapped-contacts.csv": contacts,
    }
    offsets = Counter()
    for name, rows in files.items():
        original = [dict(r) for r in rows if int(r["trial"]) <= 200]
        if name == "encounters.csv":
            for row in original:
                row["index0"] = str(offsets[row["bank"]])
                offsets[row["bank"]] += 1
        require(
            hashlib.sha256(encode(original)).hexdigest() == expected[name],
            f"Original cohort digest mismatch for {name}",
        )
    return sum(offsets.values())


def _film(folder, info):
    """Read the ledger, periodic cell and nonbonded radii without an MD engine."""
    with np.load(folder / "as-placed.npz", allow_pickle=False) as data:
        frame = {
            "xyz": data["positions_nm"].reshape(-1, 3),
            "box": data["cell_lengths_nm"],
            "ledger": data["identity_ledger"].reshape(-1),
        }
    require(
        hashlib.sha256(frame["xyz"].astype("<f8").tobytes()).hexdigest()
        == info["coordinate_sha256"],
        "Incorrect film coordinates",
    )
    require(np.array_equal(frame["box"], info["cell_nm"]), "Incorrect cell dimensions")
    with gzip.open(folder / "film-system.xml.gz") as xml:
        root = ElementTree.parse(xml)
    masses = np.array([float(p.get("mass")) for p in root.find("Particles")])
    sigma = np.array(
        [float(p.get("sig")) for p in root.find("./Forces/Force[@type='NonbondedForce']/Particles")]
    )
    frame["slab"] = Slab(frame["xyz"], frame["box"], masses, sigma, frame["ledger"], info["sites"])
    frame["sites"] = {v["original_PCDA_id0"]: v for v in info["sites"]}
    return frame


def _window(travel, stop):
    if travel <= 10.0:
        return "hit"
    return "miss" if stop <= 10.0 else "unresolved"


def _check_cations(row, cats, component, first, stop, visits, pose, direction, bottom):
    """Identify hits by cation label, retaining both members of each sulfate unit."""
    check_id = row["id"]
    by_label = {c["cation"]: c for c in cats}
    require(len(by_label) == len(cats) == len(component["cations"]), check_id)
    outcomes = []
    for c, distance in zip(component["cations"], first[:-1], strict=True):
        saved = by_label[c["label"]]
        # In a sulfate approach the two cations can reach their lower exits
        # at different travel values even though both share a steric stop.
        lower = (pose[c["heavy0"], 2].max() - bottom + 1.0) / -direction[2]
        outcomes.append(_window(distance, min(stop, lower)))
        require(saved["by_10nm"] == outcomes[-1], check_id)
        if np.isfinite(distance):
            require(
                saved["outcome"] == "hit"
                and abs(distance - float(saved["first_hit_travel_nm"])) < 1e-10,
                check_id,
            )
        else:
            require(saved["outcome"] == "miss" and saved["first_hit_travel_nm"] == "", check_id)
        for field in ("direct_sites0", "directional_sites0"):
            measured = {
                v["original_PCDA_id0"]
                for v in visits.values()
                if v["cation"] == c["label"] and (field == "direct_sites0" or v["directional"])
            }
            require(measured == {int(s) for s in saved[field].split()}, check_id)

    return (
        "hit"
        if "hit" in outcomes
        else ("miss" if all(v == "miss" for v in outcomes) else "unresolved")
    )


def _check_path(row, frame, component, result, cats, contacts, pose, direction):
    first, stop, blocker, visits = result
    key = row["id"]
    require(abs(stop - float(row["end_travel_nm"])) < 1e-10, f"Steric stop for {key}")
    require(row["path_end"] == ("steric_limit" if blocker is not None else "below_film"), key)
    require(row["counter_hit"] == str(np.isfinite(first[-1])), key)
    if np.isfinite(first[-1]):
        require(abs(float(row["counter_first_hit_nm"]) - first[-1]) < 1e-10, key)
    if blocker is not None:
        i, j, floor = blocker
        atom = frame["ledger"][j]
        require(
            (
                int(row["blocker_probe_atom0"]),
                int(row["blocker_chain1"]),
                int(row["blocker_atom_map"]),
            )
            == (i, atom["chain"], atom["map"])
            and abs(floor - float(row["steric_floor_nm"])) < 1e-11,
            f"Blocker for {key}",
        )
        require(
            row["blocker_component"] == ("counterion" if i in component["counter"] else "cation"),
            key,
        )
    outcome = _check_cations(
        row, cats, component, first, stop, visits, pose, direction, frame["slab"].bottom
    )
    require(row["by_10nm"] == outcome, key)

    def identity(v):
        return v["cation"], int(v["original_PCDA_id0"]), int(v["oxygen_map"]), v["oxygen_role"]

    actual = {identity(v): v for v in visits.values()}
    require(
        len(actual) == len(visits) == len(contacts)
        and set(actual) == {identity(v) for v in contacts},
        f"Mapped oxygen contacts for {key}",
    )
    for saved in contacts:
        current = actual[identity(saved)]
        for field in ("directional", "directional_by_10nm", "chain_id1", "repeat1", "bonded_H0"):
            require(
                saved[field] == ("" if current[field] is None else str(current[field])),
                f"{key} {field}",
            )
        for field in (
            "first_direct_nm",
            "closest_N_O_nm",
            "best_angle_deg",
            "witness_travel_nm",
            "witness_N_O_nm",
        ):
            tolerance = 1e-8 if field == "best_angle_deg" else 1e-10
            matches = (
                saved[field] == ""
                if current[field] is None
                else abs(float(saved[field]) - current[field]) < tolerance
            )
            require(matches, f"{key} {field}")
    hits = int(np.isfinite(first[:-1]).sum())
    require(hits == int(row["cation_hits"]) and row["outcome"] == ("hit" if hits else "miss"), key)
    direct = bool(visits)
    directional = any(v["directional"] for v in visits.values())
    require(row["direct"] == str(direct) and row["directional"] == str(directional), key)
    return {
        "approaches": 1,
        "hits": int(bool(hits)),
        "misses": int(not hits),
        "direct": int(direct),
        "directional": int(directional),
    }


def _group(rows, draws):
    grouped = defaultdict(list)
    for row in rows:
        key = row["id"]
        require(
            key in draws
            and all(row[k] == draws[key][k] for k in ("film", "drug", "trial", "labels")),
            f"Unregistered or inconsistent encounter {key}",
        )
        grouped[key].append(row)
    return grouped


def replay(core: Path) -> dict:
    """Reconstruct every registered transform and rescore all 16,000 continuous paths."""
    core = Path(core)
    enc = core / "encounters"
    units = read(enc / "encounter-results.csv")
    cats = read(enc / "cation-results.csv")
    contacts = read(enc / "mapped-contacts.csv")
    transforms = read(enc / "encounters.csv.gz")
    draws = {r["id"]: r for r in transforms}
    by_unit = {r["id"]: r for r in units}
    require(
        len(draws) == len(transforms) == len(by_unit) == len(units) == 16000
        and set(by_unit) == set(draws),
        "Incomplete encounter registration",
    )
    templates = {
        (v["drug"], v["labels"]): v for v in json.loads((enc / "probe-templates.json").read_bytes())
    }
    components = json.loads((enc / "components.json").read_bytes())
    original = _baseline(enc, transforms, units, cats, contacts)
    require(original == 3200, "Incorrect baseline size")
    require(
        [v for v in contacts if v["directional"] == "True"]
        == read(enc / "directional-witnesses.csv"),
        "Directional contact ledger differs",
    )
    frames = {f: _film(core / "films" / f, components["films"][f]) for f in FILMS}
    cat_groups = _group(cats, draws)
    site_groups = _group(contacts, draws)
    totals = defaultdict(Counter)
    windows = defaultdict(Counter)
    witnesses = []
    checked_poses = 0
    for row in units:
        key = row["id"]
        draw = draws[key]
        film, drug = row["film"], row["drug"]
        require(all(draw[k] == row[k] for k in ("film", "drug", "labels", "trial")), key)
        template = templates[drug, draw["labels"]]
        cp = components["probes"][draw["bank"]]
        require((cp["drug"], cp["labels"]) == (drug, draw["labels"]), key)
        frame = frames[film]
        pose, direction = state(draw, template, frame)
        require(
            hashlib.sha256(pose.astype("<f8").tobytes()).hexdigest() == draw["salt_xyz_sha256"],
            f"Starting pose for {key}",
        )
        checked_poses += 1
        result = scan(frame["slab"], pose, direction, template, cp)
        verify_segment(frame["slab"], pose, direction, template, cp, *result)
        totals[film, drug].update(
            _check_path(row, frame, cp, result, cat_groups[key], site_groups[key], pose, direction)
        )
        windows[film, drug][row["by_10nm"]] += 1
        for c in site_groups[key]:
            if c["directional"] == "True":
                site = frame["sites"][int(c["original_PCDA_id0"])]
                witnesses.append(witness(draw, c, template, cp, frame, site))
    require(
        len(totals) == 16 and all(t["approaches"] == 1000 for t in totals.values()),
        "Incorrect trials per film and salt",
    )
    summary = read(enc / "summary.csv")
    require(
        len(summary) == 16 and {(r["film"], r["drug"]) for r in summary} == set(totals),
        "Saved summary is incomplete",
    )
    for row in summary:
        t = totals[row["film"], row["drug"]]
        window = windows[row["film"], row["drug"]]
        require(
            [window[k] for k in ("hit", "miss", "unresolved")]
            == [int(row[k]) for k in ("hits_by_10nm", "misses_by_10nm", "unresolved_by_10nm")],
            "Inconsistent counts in the 10 nm window",
        )
        require(
            [t[k] for k in ("approaches", "hits", "misses", "direct", "directional")]
            == [
                int(row[k])
                for k in (
                    "encounters",
                    "hits",
                    "misses",
                    "direct_encounters",
                    "directional_encounters",
                )
            ],
            f"Condition counts for {row['film']} {row['drug']}",
        )
    require(
        len(witnesses)
        == len({(by_unit[w["id"]]["film"], w["original_PCDA_id0"]) for w in witnesses})
        == 11,
        "Unexpected number of distinct directional sites",
    )
    return {
        "counts_by_condition": [dict(film=f, drug=d, **totals[f, d]) for f in FILMS for d in DRUGS],
        "totals": dict(sum(totals.values(), Counter())),
        "checked_pose_hashes": checked_poses,
        "original_draws": original,
        "directional_witnesses": witnesses,
    }
