"""Read all deposited DCD and drying frames using relative SPADES paths and NumPy.

Writes supplements.json outside the release. No simulation software is required.
Paths inside the original indexes refer to the RC1 layout. Only the explicit
conversions below are accepted. The THF DCD accompanies a higher precision state.
"""

import csv
import gzip
import hashlib
import io
import json
import struct
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np

from .paths import external_output

SOLVENTS = ("acetone", "chloroform", "ethanol", "thf")
WET = "01_solution_preparation"
DRY = "02_solvent_removal"
FILM = "03_virtual_polymerization"
PCDA = 120 * 69


def check(ok, description):
    if not ok:
        raise ValueError(description)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_topology(wet):
    sel = json.loads((wet / "selection.json").read_bytes())
    top = json.loads((wet / "first-10ns/topology.json").read_bytes())
    cif = gzip.decompress((wet / "parent.cif.gz").read_bytes())
    check(sel["solvent"] == wet.name and sha(cif) == sel["source_cif_sha256"], wet.name)
    ids = []
    for line in cif.decode().splitlines():
        if line.startswith(("ATOM ", "HETATM ")):
            cols = line.split()
            i = len(ids)
            check(int(cols[1]) == i + 1, "CIF atom serial")
            if i < PCDA:
                check(
                    cols[5] == "PCD"
                    and cols[3] == top["atom_names"][i % 69]
                    and cols[2] == top["elements"][i % 69],
                    "PCDA topology",
                )
            else:
                check(cols[5] == sel["solvent_residue"], "solvent residue type")
            ids.append(int(cols[8]) - 1)
    ids = np.asarray(ids)
    sizes = np.bincount(ids)
    check(
        len(ids) == sel["wet_atom_count"] == top["full_source_atom_count"]
        and np.array_equal(ids[:PCDA], np.arange(PCDA) // 69)
        and len(sizes) == 120 + sel["wet_solvent_count"]
        and np.all(sizes[:120] == 69)
        and np.all(sizes[120:] == sel["atoms_per_solvent"]),
        "CIF residue counts",
    )
    check(
        top["index_base"] == 0
        and np.array_equal(top["source_atom_indices"], np.arange(PCDA).reshape(120, 69)),
        "PCDA source indexing",
    )
    return ids, sizes


def record(stream, size=None):
    mark = stream.read(4)
    (length,) = struct.unpack("<i", mark)
    check(0 < length < 10000000 and (size is None or size == length), "DCD record size")
    block = stream.read(length)
    check(len(block) == length and stream.read(4) == mark, "DCD delimiter mismatch")
    return block


def dcd(path, entry, n_atoms):
    """Decode the fixed OpenMM little-endian DCD format used by this dataset."""
    raw = path.read_bytes()
    check(len(raw) == entry["dcd_bytes"] and sha(raw) == entry["sha256"], path.name)
    stream = io.BytesIO(raw)
    header = record(stream, 84)
    count, first, step, last = struct.unpack_from("<4i", header, 4)
    check(
        header[:4] == b"CORD"
        and count == entry["frames"]
        and step == 10000
        and first + (count - 1) * step == last,
        "DCD segment clock",
    )
    title = record(stream)
    check(
        len(title) == 4 + 80 * struct.unpack_from("<i", title)[0]
        and struct.unpack("<i", record(stream, 4)) == (n_atoms,),
        "DCD atom count or title",
    )
    for j in range(count):
        cell = np.frombuffer(record(stream, 48), dtype="<f8")
        check(
            np.isfinite(cell).all()
            and np.all(cell[[1, 3, 4]] == 0)
            and np.all(cell[[0, 2, 5]] > 0),
            "orthorhombic DCD cell",
        )
        xyz = np.column_stack(
            [np.frombuffer(record(stream, n_atoms * 4), dtype="<f4") for _ in range(3)]
        )
        check(np.isfinite(xyz).all(), "nonfinite DCD coordinates")
        # Retain the original float32 angstrom-to-nm conversion used by the reduced export.
        yield first + j * step, xyz / np.float32(10), np.diag(cell[[0, 2, 5]] / 10)
    check(not stream.read(1), "trailing DCD data")


def verify_wet(wet, records, atoms):
    sol = wet.name
    inv = {r["sha256"]: r for r in json.loads((wet / "dcd-inventory.json").read_bytes())}
    short = wet / "first-10ns"
    index = json.loads((short / "frame-index.json").read_bytes())
    with np.load(short / "trajectory.npz", allow_pickle=False) as f:
        idx = f["source_atom_indices"]
        xyz, boxes = f["positions_nm"], f["box_vectors_nm"]
        absolute, free = f["time_ps"], f["production_time_ps"]
        segments, local = f["source_segment"], f["source_frame_index"]
    check(
        len(index) == 500
        and np.array_equal(idx, np.arange(PCDA).reshape(120, 69))
        and xyz.shape == (500, 120, 69, 3)
        and np.isfinite(xyz).all()
        and boxes.shape == (500, 3, 3)
        and np.all(np.isfinite(boxes))
        and np.all(np.linalg.det(boxes) > 0)
        and np.array_equal(free, np.arange(20, 10001, 20))
        and np.array_equal(absolute, free + 6200),
        "10 ns reduced wet arrays",
    )
    for i, r in enumerate(index):
        check(
            r["frame_index"] == i
            and r["time_ps"] == absolute[i]
            and r["production_time_ps"] == free[i]
            and r["segment"] == segments[i]
            and r["source_frame_index"] == local[i]
            and int(inv[r["source_sha256"]]["segment"]) == segments[i],
            "reduced frame index",
        )
    seen = set()
    paths = set()
    for row in records:
        seg = int(row["segment"])
        name = f"production-first-5ns/segment-{seg:04d}.dcd"
        entry = inv[row["sha256"]]
        check(
            row["member"] == f"histories/{sol}/wet/{name}"
            and row["topology"] == f"histories/{sol}/wet/parent.cif.gz"
            and entry["segment"] == row["segment"]
            and int(row["atoms"]) == atoms
            and int(row["frames"]) == entry["frames"] == 25
            and int(row["bytes"]) == entry["dcd_bytes"]
            and int(row["step_stride"]) == 10000
            and float(row["cadence_ps"]) == 20,
            f"{sol} wet manifest {seg}",
        )
        paths.add(wet / name)
        for j, (step, pos, box) in enumerate(dcd(wet / name, entry, atoms)):
            t = step * 0.002
            i = int((t - 6200) / 20) - 1
            check(
                0 <= i < 250
                and i not in seen
                and t == absolute[i]
                and step == int(row["first_step"]) + j * 10000
                and segments[i] == seg
                and local[i] == j
                and index[i]["source_sha256"] == row["sha256"],
                "wet frame mapping",
            )
            if j in (0, 24):
                end = "first" if j == 0 else "last"
                check(
                    t == float(row[end + "_abs_ps"]) and free[i] == float(row[end + "_free_ps"]),
                    "wet time range",
                )
            check(
                np.array_equal(pos[idx], xyz[i]) and np.array_equal(box, boxes[i]),
                f"{sol} wet PCDA or cell mismatch at {t} ps",
            )
            seen.add(i)
    check(len(records) == len(paths) == 10 and len(seen) == 250, "wet 5 ns coverage")
    witness = json.loads((wet / "dcd-parent-crosscheck.json").read_bytes())
    entry = inv[witness["dcd_sha256"]]
    parent = wet / ("segment-" + entry["segment"] + ".dcd")
    check(
        witness["segment"] == entry["segment"]
        and witness["solvent"] == sol
        and witness["atoms"] == atoms
        and witness["dcd_frames"] == entry["frames"]
        and set(wet.rglob("*.dcd")) == paths | {parent},
        "DCD parent inventory",
    )
    maximum = None
    for j, (step, pos, box) in enumerate(dcd(parent, entry, atoms)):
        if j == witness["frame0"]:
            with np.load(wet / "parent-coordinates.npz", allow_pickle=False) as p:
                maximum = float(np.max(np.abs(pos - p["positions_nm"])))
                cell_error = float(np.max(np.abs(box - p["box_vectors_nm"])))
            check(
                maximum == witness["max_position_difference_nm"]
                and cell_error == witness["max_box_difference_nm"]
                and step == witness["dcd_header_step"]
                and step * 0.002 == witness["dcd_absolute_time_ps"],
                "parent DCD crosscheck",
            )
    check(maximum is not None, "missing parent frame")
    return {
        "supplemental_segments": len(paths),
        "whole_system_frames_matched_to_reduced": len(seen),
        "max_PCDA_and_box_delta_nm": 0,
        "reduced_frames": 500,
        "topology_atoms": atoms,
        "parent_segment": entry["segment"],
        "parent_segment_frames": entry["frames"],
        "parent_source": witness["parent_source"],
        "parent_max_coordinate_delta_nm": maximum,
    }


def locate(root, row):
    sol = row["solvent"]
    rel = PurePosixPath(row["file"])
    check(
        sol in SOLVENTS
        and not rel.is_absolute()
        and ".." not in rel.parts
        and chr(92) not in row["file"],
        "invalid drying path",
    )
    if row["location"] == "supplement":
        check(rel.parts[0] == sol, "drying solvent prefix")
        return root / DRY / rel
    check(row["location"] == "integrated-core", "unknown drying location")
    if rel.parts[:3] == ("histories", sol, "dry"):
        return root / DRY / sol / rel.name
    check(rel.as_posix() == f"films/{sol}/native-endpoint.npz", "unknown drying reference")
    return root / FILM / sol / rel.name


def read_state(root, row):
    path = locate(root, row)
    data = path.read_bytes()
    check(len(data) == int(row["bytes"]) and sha(data) == row["sha256"], row["file"])
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    return arrays


def inspect_frame(root, top, row, equivalent=None):
    data = read_state(root, row)
    name = row["file"]
    check(all(a.dtype.kind in "iufb" and np.isfinite(a).all() for a in data.values()), name)
    if equivalent is not None:
        src = read_state(root, equivalent)
        check(
            equivalent["sha256"] != row["sha256"]
            and data.keys() == src.keys()
            and all(np.array_equal(data[k], src[k]) for k in src),
            name,
        )
    xyz, box, idx = data["positions_nm"], data["box_vectors_nm"], data["source_atom_indices"]
    ids, sizes = top[row["solvent"]]
    check(
        float(data["time_ps"]) == int(row["time_ps"])
        and box.shape == (3, 3)
        and np.linalg.det(box) > 0
        and xyz.shape == (int(row["atoms"]), 3)
        and idx.dtype.kind in "iu"
        and idx.shape == (len(xyz),)
        and idx.min() >= 0
        and idx.max() < len(ids),
        name,
    )
    if not np.all(idx[1:] > idx[:-1]):
        order = np.argsort(idx)
        idx, xyz = idx[order], xyz[order]
        check(np.all(idx[1:] > idx[:-1]), name)
    counts = np.bincount(ids[idx], minlength=len(sizes))
    check(np.all((counts == sizes) | (counts == 0)) and np.all(counts[:120] == 69), name)
    rep = (equivalent or row).get("representation", "full")
    if rep == "full":
        check(
            data["velocities_nm_ps"].shape == xyz.shape
            and row["source_full_sha256"] == row["sha256"]
            and np.count_nonzero(counts) == 120 + int(row["solvent_remaining"]),
            name,
        )
    else:
        check(rep == "pcda-only" and len(idx) == PCDA, name)
    return np.packbits(counts > 0), (sha(xyz[:PCDA].tobytes()), sha(box.tobytes()))


def reconcile_logs(dry, primary):
    by_hash = {r["full_coordinate_sha256"]: r for r in rows(dry / "drying-local-intervals.csv")}
    events = defaultdict(set)
    for r in rows(dry / "deletion-events.csv"):
        events[r["event_log_sha256"]].add(int(r["source_residue_id0"]))
    by_time = {
        (r["solvent"], int(r["time_ps"])): r for r in primary if r["representation"] == "full"
    }
    check(
        len(by_time) == 3699 and set(by_hash) == {r["sha256"] for r in by_time.values()},
        "drying interval and whole-frame inventories",
    )
    counts = Counter()
    with zipfile.ZipFile(dry / "supplement-index/native-interval-evidence.zip") as z:
        index = list(csv.DictReader(io.StringIO(z.read("index.csv").decode())))
        listed = {r["member"]: r["sha256"] for r in index}
        check(
            len(index) == len(listed) == len(z.namelist()) - 1
            and set(z.namelist()) == set(listed) | {"index.csv"},
            "interval ZIP inventory",
        )
        for item in index:
            member = item["member"]
            content = z.read(member)
            stamp = (item["solvent"], int(item["time_ps"]))
            row = by_time[stamp]
            digest = row["sha256"]
            record = by_hash[digest]
            check(
                len(content) == int(item["bytes"])
                and sha(content) == item["sha256"]
                and digest == item["coordinate_sha256"]
                and record["solvent"] == stamp[0]
                and float(record["end_ps"]) == stamp[1],
                member,
            )
            typ = PurePosixPath(member).name
            counts[typ] += 1
            if typ == "metadata.json":
                meta = json.loads(content)
                check(
                    meta["hashes"]["coordinates.npz"] == digest
                    and int(meta["solvent_remaining"]) == int(row["solvent_remaining"]),
                    member,
                )
                for suffix in ("metrics.csv", "removals.json"):
                    sibling = str(PurePosixPath(member).with_name(suffix))
                    if sibling in listed:
                        check(meta["hashes"][suffix] == listed[sibling], sibling)
            elif typ == "metrics.csv":
                end = list(csv.DictReader(io.StringIO(content.decode())))[-1]
                check(float(end["solvent_remaining"]) == int(row["solvent_remaining"]), member)
            elif typ == "removals.json":
                deleted = [i for e in json.loads(content) for i in e["source_residue_ids"]]
                check(
                    record["event_log"] == "present"
                    and item["sha256"] == record["event_log_sha256"]
                    and len(set(deleted)) == len(deleted)
                    and set(deleted) == events[item["sha256"]],
                    member,
                )
            else:
                raise ValueError(member)
    check(
        counts == {"metadata.json": 3699, "removals.json": 3447, "metrics.csv": 3447},
        "native interval file counts",
    )
    return by_hash, events, counts


def verify_dry(root, top):
    dry = root / DRY
    catalog = dry / "supplement-index"
    primary = rows(catalog / "frames.csv")
    extra = rows(catalog / "source-equivalents-and-holds.csv")
    holds = rows(catalog / "fixed-composition-holds.csv")
    indexed = {r["sha256"]: r for r in primary}
    all_files = {locate(root, r) for r in primary + extra if r["location"] == "supplement"}
    saved = {
        p
        for sol in SOLVENTS
        for group in ("full", "pcda-only", "equivalent-encodings", "fixed-composition-hold")
        for p in (dry / sol / group).glob("*.npz")
    }
    check(
        len(primary) == len(indexed) == 4562
        and len(extra) == 27
        and len(all_files) == 4576
        and saved == all_files,
        "drying supplemental inventory",
    )
    by_hash, events, counts = reconcile_logs(dry, primary)
    stats = {s: Counter() for s in SOLVENTS}
    states = {s: [] for s in SOLVENTS}
    signatures = {}
    # Bounded threads keep only packed residue masks and two short digests per state.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row, (mask, signature) in zip(
            primary, pool.map(lambda r: inspect_frame(root, top, r), primary), strict=True
        ):
            sol = row["solvent"]
            t = int(row["time_ps"])
            check(row["topology"] == f"histories/{sol}/wet/parent.cif.gz", "parent topology")
            stats[sol][row["representation"]] += 1
            key = sol, t, row["source_full_sha256"]
            if key in signatures:
                check(
                    signature == signatures[key],
                    "different PCDA coordinates or cell in paired frames",
                )
                stats[sol]["same_parent_joins"] += 1
            signatures[key] = signature
            if row["representation"] == "full":
                states[sol].append((t, mask, row["sha256"]))
    end_masks = {}
    for sol in SOLVENTS:
        prev_time = 0
        prev = top[sol][1] > 0
        for t, mask, digest in sorted(states[sol], key=lambda v: v[0]):
            cur = np.unpackbits(mask, count=len(prev)).astype(bool)
            check(t > prev_time and not np.any(cur & ~prev), "drying chronology or new residue")
            interval = by_hash[digest]
            if float(interval["start_ps"]) == prev_time and interval["event_log"] == "present":
                removed = set(np.flatnonzero(prev & ~cur))
                check(events[interval["event_log_sha256"]] == removed, f"{sol} {t} ps deletion IDs")
                stats[sol]["adjacent_logged_transitions"] += 1
                stats[sol]["verified_deletions"] += len(removed)
            else:
                stats[sol]["transitions_without_adjacent_log"] += 1
            prev_time, prev = t, cur
        end_masks[sol] = np.packbits(prev)
    expected = {
        "chloroform": (2515, 141, 42, 2427, 5337),
        "acetone": (587, 190, 18, 502, 883),
        "thf": (87, 256, 11, 0, 0),
        "ethanol": (510, 276, 6, 502, 680),
    }
    fields = (
        "full",
        "pcda-only",
        "same_parent_joins",
        "adjacent_logged_transitions",
        "verified_deletions",
    )
    for sol, result in stats.items():
        for field in fields:
            result.setdefault(field, 0)
        check(tuple(result[k] for k in fields) == expected[sol], f"{sol} transition counts")
    equivalents = 0
    available = set()
    for row in extra:
        ref = row["corresponding_archived_frame_sha256"]
        canon = indexed[ref] if ref else None
        mask, _ = inspect_frame(root, top, row, canon)
        if canon is not None:
            check(
                all(
                    row[k] == canon[k]
                    for k in (
                        "solvent",
                        "time_ps",
                        "atoms",
                        "solvent_remaining",
                        "source_full_sha256",
                    )
                ),
                "equivalent frame identity",
            )
            equivalents += 1
        else:
            check(np.array_equal(end_masks[row["solvent"]], mask), "fixed-composition atom mapping")
            available.add((row["solvent"], row["time_ps"], row["file"], row["sha256"]))
    check(equivalents == 22 and len(available) == 5, "alternate encodings or endpoints")
    times = defaultdict(list)
    supplied = 0
    for row in holds:
        times[row["solvent"]].append(int(row["time_ps"]))
        if row["local_payload"]:
            check(
                (row["solvent"], row["time_ps"], row["local_payload"], row["coordinate_sha256"])
                in available,
                "hold index",
            )
            supplied += 1
        else:
            check(row["location"] == "historical metadata", "hold coverage")
    check(
        set(times) == {"chloroform", "acetone", "thf"}
        and supplied == 4
        and all(len(v) == 400 and np.all(np.diff(sorted(v)) == 50) for v in times.values()),
        "scheduled hold times",
    )
    return {
        "primary_rows": len(primary),
        "supplemental_coordinate_files": len(all_files),
        "equivalent_encodings": equivalents,
        "hold_payloads": supplied,
        "metadata_only_hold_rows": len(holds) - supplied,
        "native_interval_records": counts,
        "per_solvent": stats,
        "adjacent_logged_transitions": sum(
            r["adjacent_logged_transitions"] for r in stats.values()
        ),
        "verified_deletions": sum(r["verified_deletions"] for r in stats.values()),
    }


def verify(root: Path, output: Path):
    root, output = root.resolve(), external_output(output, root)
    output.mkdir(parents=True)
    report = output / "supplements.json"
    check(not report.exists(), "Choose a fresh results directory")
    manifest = rows(root / WET / "supplement-index/manifest.csv")
    check(len(manifest) == 40, "wet supplement count")
    top = {s: read_topology(root / WET / s) for s in SOLVENTS}
    wet = {
        s: verify_wet(root / WET / s, [r for r in manifest if r["solvent"] == s], len(top[s][0]))
        for s in SOLVENTS
    }
    print(
        "Verified 44 DCD segments and 1,000 overlapping wet frames. Checking drying files.",
        flush=True,
    )
    dry = verify_dry(root, top)
    result = {"status": "PASS", "wet": wet, "drying": dry}
    with report.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return result
