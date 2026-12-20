"""Read the SPADES H4-capped product and check its static OpenMM XML records."""

import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


def _check(ok, label):
    if not ok:
        raise ValueError(label)


@dataclass(frozen=True)
class Tetramer:
    """Atom rows follow the chemical map order in the product SDF."""

    chemistry: dict
    identities: list
    positions_nm: np.ndarray
    bond_indices: np.ndarray


def load_tetramer(root: Path) -> Tetramer:
    """Check atom mapping, bond orders, formal charge and assigned charges in SPADES."""
    folder = Path(root) / "03_virtual_polymerization" / "tetramer_model"
    chem = json.loads((folder / "tetramer-chemistry.json").read_bytes())
    ids = json.loads((folder / "product-identity.json").read_bytes())["rows"]
    maps = [r[0] for r in ids]
    elements = chem["site_elements"]
    _check(
        len(set(maps)) == len(maps) == 280 and maps == chem["site_maps"] == chem["final"]["maps"],
        "template order",
    )
    _check(Counter(elements) == {"C": 100, "H": 172, "O": 8}, "formula")
    _check(
        [r[1] for r in ids] == [{"C": 6, "H": 1, "O": 8}[e] for e in elements], "element mapping"
    )
    _check([r[0] for r in ids if r[-1]] == [9001, 9002, 9011, 9012], "terminal H")
    sdf = (folder / "tetramer.sdf").read_bytes()
    _check(sha256(sdf).hexdigest() == chem["tetramer_sdf_sha256"], "SDF digest")
    lines = sdf.decode().splitlines()

    # This is a reader for the release's simple V3000 atom and bond blocks only.
    def section(tag):
        start = lines.index("M  V30 BEGIN " + tag) + 1
        end = lines.index("M  V30 END " + tag)
        return [s.split()[2:] for s in lines[start:end]]

    atoms = section("ATOM")
    _check(
        [int(s[0]) for s in atoms] == list(range(1, 281))
        and [int(s[5]) for s in atoms] == maps
        and [s[1] for s in atoms] == elements,
        "SDF identities",
    )
    xyz = np.array([s[2:5] for s in atoms], dtype=float) / 10
    graph = {tuple(sorted((a, b))): order for a, b, order, *_ in chem["bonds"]}
    entries = section("BOND")
    _check(all(1 <= int(i) <= 280 for s in entries for i in s[2:4]), "SDF bond indices")
    sdf_graph = {
        tuple(sorted((maps[int(s[2]) - 1], maps[int(s[3]) - 1]))): int(s[1]) for s in entries
    }
    _check(
        len(graph) == len(entries) == len(chem["bonds"]) == 279 and graph == sdf_graph,
        "SDF connectivity and bond orders",
    )
    _check(
        {(a, b) for a, b, n, stereo, _ in chem["bonds"] if stereo == "E" and n == 2}
        == {(123, 225), (223, 325), (323, 425)},
        "E link model",
    )
    for a, b in [(125, 9001), (125, 9002), (423, 9011), (423, 9012)]:
        _check(graph.get((a, b)) == 1, "cap bond")
    for base in (100, 200, 300, 400):
        for a, b, order in [
            (23, 26, 1),
            (26, 27, 3),
            (25, 27, 1),  # enyne
            (1, 24, 1),
            (2, 24, 2),
            (1, 69, 1),
        ]:  # neutral COOH
            _check(graph.get((base + a, base + b)) == order, "backbone or acid bond")
    bonds = np.array([(maps.index(a), maps.index(b)) for a, b in graph])
    q = chem["final"]["charges"]
    _check(
        len(q) == 280
        and math.fsum(q) == chem["final"]["sum_e"]
        and abs(math.fsum(q)) < 1e-12
        and chem["total_formal_charge"] == 0
        and chem["site_formal_charges"] == [0] * 280,
        "template charge",
    )
    return Tetramer(chem, ids, xyz, bonds)


def _exceptions(bonds, terms, n, counts):
    """Every pair separated by one to three bonds requires one exception."""
    neighbors = {}
    for a, b in bonds:
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    distance = {}
    for i in neighbors:
        seen, frontier = {i}, {i}
        for step in range(1, 4):
            frontier = {k for j in frontier for k in neighbors[j]} - seen
            seen.update(frontier)
            distance.update({(i, j): step for j in frontier if i < j})
    _check(
        {str(d): size * n for d, size in Counter(distance.values()).items()} == counts,
        "bond-distance exception counts",
    )
    for (pair, attributes), copies in terms.items():
        depth = distance.pop(tuple(sorted(pair)), None)
        _check(depth is not None and copies == 1, "duplicate or unexpected exception")
        if depth < 3:
            params = dict(attributes)
            _check(
                float(params["eps"]) == float(params["q"]) == 0.0, "nonzero excluded interaction"
            )
    _check(not distance, "missing exceptions")


def verify_system(path, n, template, cell, topology, reference):
    """Compare saved terms in particle order and across chains and films."""
    xml = ET.fromstring(gzip.decompress(path.read_bytes()))
    box = [[float(v.get(axis)) for axis in "xyz"] for v in xml.find("PeriodicBoxVectors")]
    _check(np.array_equal(box, np.diag(cell)), "XML cell")
    forces = {a.get("type"): a for a in xml.find("Forces")}
    _check(
        list(forces) == topology["force_types"] and len(forces) == len(xml.find("Forces")),
        "XML force types",
    )
    _check(
        [int(a.get("forceGroup")) for a in forces.values()] == topology["force_groups"]
        and len(xml.find("Constraints")) == topology["constraints"] == 0,
        "XML force groups or constraints",
    )
    nb = forces["NonbondedForce"]
    q = template.chemistry["final"]["charges"] * n
    _check([float(a.get("q")) for a in nb.find("Particles")] == q, "nonbonded charges")
    cv = forces["CustomCVForce"]
    slab = cv.find("CollectiveVariables/CollectiveVariable/Force/Particles")
    _check(
        [(int(a.get("index")), float(a.get("param1"))) for a in slab] == list(enumerate(q)),
        "slab charges",
    )
    _check(
        float(cv.find("GlobalParameters/Parameter").get("default"))
        == topology["registered_slab_coefficient"],
        "slab coefficient",
    )
    for name, block in [("mass", xml.find("Particles")), ("nonbond", nb.find("Particles"))]:
        values = [s.attrib for s in block]
        _check(
            len(values) == 280 * n and values == reference.setdefault(name, values[:280]) * n, name
        )

    for name, block, arity in [
        ("Bonds", forces["HarmonicBondForce"].find("Bonds"), 2),
        ("Angles", forces["HarmonicAngleForce"].find("Angles"), 3),
        ("Torsions", forces["PeriodicTorsionForce"].find("Torsions"), 4),
        ("Exceptions", nb.find("Exceptions"), 2),
    ]:
        _check(len(block) == topology["term_counts"][name], name + " count")
        chains = [Counter() for _ in range(n)]
        for term in block:
            params = dict(term.attrib)
            idx = [int(params.pop("p" + str(i))) for i in range(1, arity + 1)]
            cid = idx[0] // 280
            _check(0 <= cid < n and all(i // 280 == cid for i in idx), "cross-chain " + name)
            chains[cid][tuple(i % 280 for i in idx), tuple(sorted(params.items()))] += 1
        ref = reference.setdefault(name, chains[0])
        _check(all(c == ref for c in chains), name + " repeated terms")
        if name == "Bonds":
            _check(
                {tuple(sorted(idx)) for idx, _ in ref}
                == {tuple(sorted(b)) for b in template.bond_indices},
                "model and XML bonds",
            )
        if name == "Exceptions":
            _exceptions(template.bond_indices, ref, n, topology["bond_distance_exception_counts"])
