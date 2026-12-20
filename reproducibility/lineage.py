"""Trace a rescored directional witness back through the dry parent to the wet DCD."""

import gzip

import numpy as np

from .integrity import check, read, rows
from .trajectories import dcd


def chloroform(root, core, screen):
    """Resolve the recorded oxygen on chain 19 from a fresh PCDA MOSAIC screen."""
    (contact,) = (w for w in screen["directional_witnesses"] if w["id"] == "chloroform-4-829")
    wet = core / "histories/chloroform/wet"
    film = core / "films/chloroform"
    with np.load(film / "as-placed.npz", allow_pickle=False) as z:
        (chain,) = np.flatnonzero(z["chain_ids1"] == contact["chain_id1"])
        (column,) = np.flatnonzero(z["atom_maps"] == contact["oxygen_map"])
        row = z["identity_ledger"][chain, column]
        xyz = z["positions_nm"]
        check(chain * xyz.shape[1] + column == contact["film_O0"], "Flattened oxygen index")
        pcda, source, endpoint = (
            int(row[k]) for k in ("parent_id0", "source_index0", "endpoint_index0")
        )
        check(not row["cap"] and row["parent_name"] == "O1", "Carbonyl oxygen identity")
        check(
            int(z["original_ids0"][chain, contact["repeat1"] - 1])
            == pcda
            == contact["original_PCDA_id0"],
            "Original repeat",
        )
        film_xyz = xyz[chain, column].tolist()
    with np.load(film / "native-endpoint.npz", allow_pickle=False) as frame:
        check(frame["source_atom_indices"][endpoint] == source, "Native endpoint index")
        time = float(frame["time_ps"])
        dry_xyz = frame["positions_nm"][endpoint].tolist()
    (hold,) = (
        r
        for r in rows(root / "02_solvent_removal/hold-coverage.csv")
        if r["solvent"] == "chloroform"
        and float(r["time_ps"]) == time
        and r["path"] == "03_virtual_polymerization/chloroform/native-endpoint.npz"
    )
    with gzip.open(wet / "parent.cif.gz", "rt") as stream:
        atom = next(
            line.split()
            for line in stream
            if line.startswith(("ATOM ", "HETATM ")) and int(line.split()[1]) == source + 1
        )
        check(
            atom[3] == row["parent_name"] and atom[5] == "PCD" and int(atom[8]) == pcda + 1,
            "Wet residue",
        )
    with np.load(wet / "parent-coordinates.npz", allow_pickle=False) as data:
        xyz, cell = data["positions_nm"], data["box_vectors_nm"]
    selection = read(wet / "selection.json")
    ix = selection["source_frame0"]
    pin = read(wet / "dcd-parent-crosscheck.json")
    (entry,) = (e for e in read(wet / "dcd-inventory.json") if e["sha256"] == pin["dcd_sha256"])
    check(0 <= ix < entry["frames"], "DCD frame")
    path = wet / (selection["source_segment"] + ".dcd")
    for j, (step, coords, box) in enumerate(dcd(path, entry, len(xyz))):
        if j == ix:
            check(
                np.array_equal(coords, xyz) and np.allclose(box, cell, rtol=0, atol=1e-12),
                "DCD positions or cell",
            )
            check(step * 0.002 == selection["absolute_time_ps"], "DCD clock")
    return {
        "contact": contact,
        "film_oxygen_xyz_nm": film_xyz,
        "source_atom0": source,
        "endpoint_atom0": endpoint,
        "wet_cif_residue1": pcda + 1,
        "atom_name": atom[3],
        "dry_hold_frame": hold["segment"],
        "dry_hold_time_ps": time,
        "native_endpoint_xyz_nm": dry_xyz,
        "wet_segment": selection["source_segment"],
        "wet_frame0": ix,
        "wet_absolute_ps": selection["absolute_time_ps"],
        "wet_free_ns": selection["free_time_ns"],
        "wet_xyz_nm": xyz[source].tolist(),
    }
