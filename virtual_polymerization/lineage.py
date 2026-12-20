"""Cross-check the SPADES dataset's original wet atom, drying frame, quartet and product identities."""

import csv
import gzip
import json
from collections import defaultdict
from hashlib import sha256

import numpy as np

from .geometry import directed_quartets
from .model import _check


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="," if path.suffix == ".csv" else "\t"))


def parent_atoms(folder, wet, spec, native, template):
    """Check surviving atom correspondence using the original ordered PCDA CIF."""
    cif = gzip.decompress((wet / "parent.cif.gz").read_bytes())
    _check(sha256(cif).hexdigest() == spec["source_topology_sha256"], "actual parent topology")
    atoms = sorted(
        rows(folder / "native-atom-map.tsv.gz"), key=lambda a: int(a["full_endpoint_atom_index0"])
    )
    indices = native["source_atom_indices"].tolist()
    _check(
        len(set(indices)) == len(indices) == len(atoms) == len(native["positions_nm"])
        and [int(a["original_cif_atom_index0"]) for a in atoms] == indices,
        "native source order",
    )
    by_source = dict(zip(indices, atoms))

    # The atom and connectivity blocks have the same column order in all four SPADES CIFs.
    named = defaultdict(set)
    found = set()
    for line in cif.splitlines():
        if line.startswith(b"bond"):
            w = line.split()
            if w[3] == b"PCD":
                _check(w[2:5] == w[6:9], "parent interresidue bond")
                named[int(w[4])].add(tuple(sorted((w[5].decode(), w[9].decode()))))
        elif line.startswith((b"HETATM ", b"ATOM ")):
            w = line.split()
            i = int(w[1]) - 1
            if i in by_source:
                a = by_source[i]
                _check(
                    [w[j].decode() for j in (6, 5, 8, 3, 2)]
                    == [
                        a[k]
                        for k in (
                            "cif_chain",
                            "cif_component",
                            "cif_residue1",
                            "atom_name",
                            "element",
                        )
                    ],
                    f"CIF identity {i}",
                )
                found.add(i)
    bonds = {tuple(sorted(pair)) for pair in template.chemistry["native_repeat_names_and_bonds"]}
    _check(
        found == set(indices)
        and len(named) == 120
        and all(named[i] == bonds for i in range(1, 121)),
        "CIF atom coverage or PCDA bonds",
    )

    residual = json.loads((folder / "omitted-solvent.json").read_bytes())
    _check(len(residual) == spec["residual_molecule_count"], "residual count")
    omitted = set()
    for mol in residual:
        _check(mol["atoms"], "empty solvent residue")
        for atom in mol["atoms"]:
            j = atom["endpoint_index0"]
            _check(0 <= j < len(atoms) and j not in omitted, "omitted solvent atom")
            identity = [
                mol["component"],
                mol["cif_chain"],
                str(mol["cif_residue"]),
                atom["name"],
                atom["element"],
            ]
            keys = ("cif_component", "cif_chain", "cif_residue1", "atom_name", "element")
            _check(
                atom["source_index0"] == indices[j] and identity == [atoms[j][k] for k in keys],
                "solvent omission",
            )
            omitted.add(j)
    for j, a in enumerate(atoms):
        _check(
            int(a["full_endpoint_atom_index0"]) == j
            and (a["cif_component"] != "PCD") == (j in omitted),
            "omitted atom accounting",
        )
        if j not in omitted:
            _check(int(a["parent_pcda_id0"]) + 1 == int(a["cif_residue1"]), "PCDA numbering")
    _check(len(atoms) - len(omitted) == 120 * 69, "original PCDA atoms")
    return atoms, residual


def check_quartets(folder, native, atoms, grouping, chain_ids, rejected):
    """Recover all 30 pre-fit quartets including rejected and unattempted groups."""
    index = {
        (int(a["parent_pcda_id0"]), a["atom_name"]): i
        for i, a in enumerate(atoms)
        if a["cif_component"] == "PCD"
    }
    _check(len(index) == 120 * 69, "unique parent atom names")
    xyz = native["positions_nm"]
    box = np.diag(native["box_vectors_nm"])[:2]
    # All four native PCDA coordinate sets are whole molecules at the reaction sites.
    c13 = xyz[[index[i, "C13"] for i in range(120)]]
    c16 = xyz[[index[i, "C16"] for i in range(120)]]
    ids, images = directed_quartets(c13, c16, box)
    _check(grouping["original_ID_base"] == 0 and len(grouping["chains"]) == 30, "quartet count")
    links = rows(folder / "link-audit.csv")
    _check(len(links) == 90, "pre-fit link count")
    disposition = []
    for i, c in enumerate(grouping["chains"]):
        cid = i + 1
        _check(
            c["chain"] == cid
            and c["original_ids0"] == ids[i].tolist()
            and c["cif_residue_ids"] == (ids[i] + 1).tolist()
            and c["cumulative_whole_monomer_xy_images"] == images[i].tolist(),
            f"quartet assignment {cid}",
        )
        state = (
            "retained"
            if cid in chain_ids
            else "last rejected trial"
            if cid == rejected
            else "unattempted after stop"
        )
        for j, oid in enumerate(ids[i]):
            disposition.append([str(cid), str(j + 1), str(oid), str(oid + 1), state])
            if j == 0:
                continue
            left = ids[i, j - 1]
            row = links[3 * i + j - 1]
            step = images[i, j] - images[i, j - 1]
            delta = c16[oid] - c13[left]
            delta[:2] += step * box
            keys = (
                "chain",
                "link",
                "C13_PCDA_id0",
                "C16_PCDA_id0",
                "image_dx",
                "image_dy",
                "cumulative_image_x",
                "cumulative_image_y",
                "C13_cif_residue",
                "C16_cif_residue",
                "C13_source_atom0",
                "C16_source_atom0",
            )
            expected = [
                cid,
                j,
                left,
                oid,
                *step,
                *images[i, j],
                left + 1,
                oid + 1,
                native["source_atom_indices"][index[left, "C13"]],
                native["source_atom_indices"][index[oid, "C16"]],
            ]
            _check(
                [int(row[k]) for k in keys] == expected
                and abs(np.linalg.norm(delta) - float(row["direct_parent_distance_nm"])) < 1e-10,
                f"pre-fit link {cid}/{j}",
            )
    _check(
        disposition == [list(r.values()) for r in rows(folder / "quartet-disposition.tsv")],
        "quartet dispositions",
    )
    return ids, images


def mapped_parent(folder, atoms, template, native, frame, fit, ids, images):
    """Return unwrapped parent positions with NaNs at artificial hydrogen sites."""
    chains = frame["chain_ids1"].tolist()
    n = len(chains)
    ledger = frame["identity_ledger"]
    product = rows(folder / "product-atom-map.tsv.gz")
    _check(len(product) == n * 280 and ledger.shape == (n, 280), "product atom count")
    for i, atom in enumerate(ledger.flat):
        ci, j = divmod(i, 280)
        m, z, r, atom_name, cap = template.identities[j]
        cid = chains[ci]
        _check(
            (
                atom["chain"],
                atom["map"],
                atom["element"],
                atom["repeat"],
                atom["parent_name"],
                atom["cap"],
            )
            == (cid, m, z, r, atom_name, cap),
            f"template atom {i}",
        )
        ep, src, oid, res = (
            int(atom[k]) for k in ("endpoint_index0", "source_index0", "parent_id0", "cif_residue")
        )
        if cap:
            _check(ep == src == oid == res == -1 and z == 1, "added H identity")
        else:
            _check(0 <= ep < len(atoms) and 1 <= r <= 4, "source index")
            a = atoms[ep]
            _check(
                int(a["original_cif_atom_index0"]) == src
                and oid == int(a["parent_pcda_id0"]) == ids[cid - 1, r - 1]
                and res == oid + 1
                and a["atom_name"] == atom_name
                and a["element"] == template.chemistry["site_elements"][j]
                and int(a["template_site1_within_repeat"]) == m % 100
                and np.array_equal(atom["group_image_xy"], images[cid - 1, r - 1]),
                f"source correspondence {i}",
            )
        record = [
            i,
            ci,
            j,
            cid,
            r,
            m,
            z,
            int(cap),
            oid,
            res,
            atom_name,
            ep,
            src,
            *atom["atom_image_xy"],
            *atom["group_image_xy"],
        ]
        _check(list(product[i].values()) == list(map(str, record)), f"product ledger {i}")

    inherited = ~ledger["cap"]
    _check(np.unique(ledger["source_index0"][inherited]).size == 276 * n, "source uniqueness")
    orig = np.full((n, 280, 3), np.nan)
    orig[inherited] = native["positions_nm"][ledger["endpoint_index0"][inherited]]
    shifts = ledger["atom_image_xy"][inherited] + ledger["group_image_xy"][inherited]
    orig[inherited, :2] += shifts * np.diag(native["box_vectors_nm"])[:2]
    _check(
        np.array_equal(orig, fit["unwrapped_parent_nm"], equal_nan=True),
        "unwrapped source coordinates",
    )
    return orig
