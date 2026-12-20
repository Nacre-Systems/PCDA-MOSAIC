"""Read selected wet parents and regenerate head-pair contacts without running MD."""

import csv
import gzip
import hashlib
import json
from xml.etree import ElementTree as ET

import numpy as np

from .integrity import check, read, rows, safe_name


def verify_catalog(core):
    catalog = core / "catalog"
    wet = rows(catalog / "wet-segments.csv")
    dry = rows(catalog / "drying-segments.csv")
    sources = rows(catalog / "drying-source-files.csv")
    target = read(catalog / "history-inventory.json")
    check(
        len(wet) == target["wet_dcd_members_verified"]
        and len(dry) == target["dry_expected_or_observed_segment_count"],
        "Historical inventory",
    )
    known = {r["id"] for r in sources}
    check(len(known) == len(sources), "Duplicate drying source")
    for record in dry:
        ids = (record["full_file_ids"] + " " + record["subset_file_ids"]).split()
        check(set(ids) <= known, "Unknown drying segment")
    for solvent, meta in target["solvents"].items():
        for records, count, length in [
            (wet, "wet_dcd_members", "wet_dcd_bytes"),
            (sources, "dry_verified_unique_source_files", "dry_verified_unique_bytes"),
        ]:
            selected = [r for r in records if r["solvent"] == solvent]
            check(
                len(selected) == meta[count]
                and sum(int(r["bytes"]) for r in selected) == meta[length],
                f"{solvent} {count} or size",
            )


def verify_parents(core):
    histories = core / "histories"
    records = rows(histories / "wet-parent-files.csv")
    check(len(records) == 12, "Parent metadata count")
    for rec in records:
        p = core / safe_name(rec["release_file"])
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rb") as f:
            check(hashlib.file_digest(f, "sha256").hexdigest() == rec["original_sha256"], p.name)
    # THF used a full-precision state instead of the rounded DCD companion.
    wet = histories / "thf/wet"
    selection = read(wet / "selection.json")
    with gzip.open(wet / "final-state.xml.gz", "rb") as f:
        check(
            hashlib.file_digest(f, "sha256").hexdigest() == selection["frame_recorded_sha256"],
            "THF state hash",
        )
        f.seek(0)
        xml = ET.parse(f).getroot()
    check(float(xml.get("time")) == selection["absolute_time_ps"], "THF time")
    with np.load(wet / "parent-coordinates.npz", allow_pickle=False) as data:
        for group, key in [("Positions", "positions_nm"), ("PeriodicBoxVectors", "box_vectors_nm")]:
            coords = [[float(e.get(k)) for k in "xyz"] for e in xml.find(group)]
            check(np.array_equal(coords, data[key]), f"THF {key}")
    return {"uncompressed_parent_files": len(records), "thf_xml_parent_exact": True}


def head_pairs(x, box):
    """Unique molecule pairs with any C25/O1/O2 distance <0.45 nm. Periodic x/y only."""
    x = np.asarray(x)
    box = np.asarray(box)
    check(x.ndim == 3 and x.shape[1:] == (3, 3) and np.isfinite(x).all(), "Head coordinates")
    check(
        box.shape == (3, 3)
        and np.isfinite(box).all()
        and np.all(np.diag(box) > 0)
        and np.array_equal(box, np.diag(box.diagonal())),
        "Expected orthorhombic box",
    )
    i, j = np.triu_indices(len(x), 1)
    delta = x[i, :, None, :] - x[j, None, :, :]
    lateral = box.diagonal()[:2]
    delta[..., :2] -= lateral * np.rint(delta[..., :2] / lateral)
    return (np.einsum("...k,...k->...", delta, delta) < 0.45**2).any(axis=(1, 2))


def _frames(core, dry, ids):
    sizes = np.bincount(ids)
    for row in rows(dry / "complete-frame-index.csv"):
        name = row["file"]
        with np.load(core / safe_name(name), allow_pickle=False) as frame:
            keep = frame["source_atom_indices"]
            xyz, vel = frame["positions_nm"], frame["velocities_nm_ps"]
            check(
                xyz.shape == vel.shape == (len(keep), 3)
                and np.isfinite(xyz).all()
                and np.isfinite(vel).all(),
                name,
            )
            check(
                len(np.unique(keep)) == len(keep) and keep.min() >= 0 and keep.max() < len(ids),
                name,
            )
            check(
                float(frame["time_ps"]) == float(row["time_ps"])
                and frame["box_vectors_nm"].shape == (3, 3),
                name,
            )
            retained = np.bincount(ids[keep], minlength=len(sizes))
            check(
                np.all((retained == sizes) | (retained == 0)) and np.all(retained[:120] == 69), name
            )
            residues = set(np.flatnonzero(retained))
            removed = set(json.loads(row["event_residue_ids0"]))
            check(
                len(residues) - 120 == int(row["solvent_remaining"])
                and not removed.intersection(residues),
                name,
            )
            if row["previous_file"]:
                with np.load(core / safe_name(row["previous_file"]), allow_pickle=False) as prev:
                    before = set(ids[prev["source_atom_indices"]])
                check(before - residues == removed and residues <= before, name)
            elif row["parent_precedes_interval"] == "yes":
                check(set(ids) - residues == removed, name)


def drying_curve(core, destination):
    curve = []
    for solvent in ("chloroform", "acetone", "thf", "ethanol"):
        base = core / "histories" / solvent
        dry = base / "dry"
        with gzip.open(base / "wet/parent.cif.gz", "rt") as stream:
            atoms = [line.split() for line in stream if line.startswith(("ATOM ", "HETATM "))]
        with np.load(base / "wet/parent-coordinates.npz", allow_pickle=False) as parent:
            check(parent["positions_nm"].shape == (len(atoms), 3), "Parent atom count")
        names = ("C25", "O1", "O2")
        order = np.array(
            [i for i, a in enumerate(atoms) if a[5] == "PCD" and a[3] in names]
        ).reshape(120, 3)
        check(all(tuple(atoms[i][3] for i in group) == names for group in order), "Head order")
        _frames(core, dry, np.array([int(a[8]) - 1 for a in atoms]))
        with (
            np.load(dry / "headgroup-trajectory.npz", allow_pickle=False) as g,
            np.load(dry / "history-observables.npz", allow_pickle=False) as h,
        ):
            check(np.array_equal(g["source_atom_indices"], order), "Original PCDA IDs")
            check(np.allclose(g["time_ps"] / 1000, h["time"], rtol=0, atol=1e-9), "Drying times")
            for t, box, x, reference in zip(
                g["time_ps"],
                g["box_vectors_nm"],
                g["positions_nm"],
                h["contacts"][:, 1],
                strict=True,
            ):
                flags = head_pairs(x, box)
                check(np.array_equal(flags, reference), f"{solvent} head pairs at {t} ps")
                curve.append((solvent, float(t), int(flags.sum())))
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["solvent", "drying_time_ps", "unique_head_head_pairs"])
        writer.writerows(curve)
    return len(curve)
