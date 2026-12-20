"""Generate path-resolved tables and acid or contact lineage for SPADES."""

import csv
import io
from statistics import median

from .integrity import check, read, rows, source_rows
from .paths import external_output

WET = "01_solution_preparation"
DRY = "02_solvent_removal"
FILM = "03_virtual_polymerization"
ACC = "04_functional_group_accessibility"
SCREEN = "05_analyte_encounters"
META = "07_metadata"
SOLVENTS = ("chloroform", "acetone", "thf", "ethanol")


def _verified_oxygens(root, specs, sites):
    """Join each product oxygen to the native parent and both encounter site lists."""
    import numpy as np

    from virtual_polymerization.lineage import rows as atom_rows

    records = rows(root / FILM / "cooh-oxygen-sites.tsv", "\t")
    oxygens = {
        (r["solvent"], r["original_PCDA_id0"], r["oxygen_role"]): r for r in records
    }
    check(len(records) == len(oxygens) == 832, "Expected 832 distinct film oxygens")
    contacts = rows(root / SCREEN / "contact_analysis/sites.csv")
    by_site = {(r["film"], r["original_PCDA_id0"]): r for r in contacts}
    acids = {(r["solvent"], r["original_PCDA_id0"]) for r in sites}
    check(
        len(contacts) == len(sites) == len(acids) == 416 and acids == by_site.keys(),
        "Expected the same 416 unique acid sites in accessibility and encounter data",
    )
    models = read(root / SCREEN / "analyte_models/components.json")["films"]
    checked = set()
    for solvent in SOLVENTS:
        folder = root / FILM / solvent
        atoms = atom_rows(folder / "native-atom-map.tsv.gz")
        native = {a["full_endpoint_atom_index0"]: a for a in atoms}
        check(len(native) == len(atoms), f"Duplicate native endpoint atom for {solvent}")
        bank = models[solvent]["sites"]
        model = {str(r["original_PCDA_id0"]): r for r in bank}
        check(
            len(model) == len(bank) and model.keys() == {p for s, p in acids if s == solvent},
            f"Encounter model site identities differ for {solvent}",
        )
        with np.load(folder / "as-placed.npz", allow_pickle=False) as frame:
            ledger = frame["identity_ledger"].reshape(-1)
        check(len(ledger) == int(specs[solvent]["film_atoms"]), f"Ledger length for {solvent}")
        for index, atom in enumerate(ledger):
            if atom["element"] != 8:
                continue
            name = str(atom["parent_name"])
            role = {"O1": "carbonyl", "O2": "hydroxyl"}.get(name)
            pid = str(atom["parent_id0"])
            key = solvent, pid, role
            check(key in oxygens and key not in checked, f"Unknown or repeated oxygen {key}")
            checked.add(key)
            row = oxygens[key]
            site = by_site[solvent, pid]
            for field, column in (
                ("map", "atom_map"),
                ("source_index0", "source_atom_index0"),
                ("endpoint_index0", "native_endpoint_index0"),
                ("chain", "chain_id1"),
                ("repeat", "repeat1"),
                ("parent_name", "parent_atom_name"),
            ):
                check(str(atom[field]) == row[column], f"Ledger mismatch for {key} at {column}")
            parent = native[row["native_endpoint_index0"]]
            check(
                parent["element"] == "O"
                and parent["parent_pcda_id0"] == pid
                and parent["atom_name"] == name
                and parent["original_cif_atom_index0"] == row["source_atom_index0"],
                f"Native atom identity mismatch for {key}",
            )
            for field, value in (
                (role + "_O0", str(index)),
                ("chain1", row["chain_id1"]),
                ("repeat1", row["repeat1"]),
            ):
                check(
                    site[field] == str(model[pid][field]) == value,
                    f"Encounter site mismatch for {key} at {field}",
                )
            check(row["film_index0"] == str(index), f"Product atom index mismatch for {key}")
    check(checked == oxygens.keys(), "Incomplete oxygen coverage in product ledgers")
    return oxygens


def tables(root):
    base = root / META / "provenance"
    catalog = source_rows(root)
    source = {(r["source"], r["source_path"]): r for r in catalog}
    check(len(source) == len(catalog), "Duplicate source mapping")
    allpaths = {r["spades_path"]: r for r in catalog}

    def rel(name, origin="rc1-core"):
        r = source[origin, name]
        check(
            (root / r["spades_path"]).stat().st_size == int(r["bytes"]),
            f"Source length differs for {name}",
        )
        return r["spades_path"]

    wet_catalog = {r["sha256"]: r for r in rows(base / "catalog/wet-segments.csv")}
    dcds = []
    for path, r in allpaths.items():
        if not path.endswith(".dcd"):
            continue
        solvent = path.split("/")[1]
        info = wet_catalog[r["sha256"]]
        check(
            info["solvent"] == solvent and info["bytes"] == r["bytes"],
            f"Wet segment identity or length differs for {path}",
        )
        dcds.append(
            {
                "solvent": solvent,
                "source_id": info["id"],
                "role": "early" if r["source"] == "rc1-wet-archive" else "parent segment",
                "first_absolute_ps": info["first_absolute_ps"],
                "last_absolute_ps": info["last_absolute_ps"],
                "frames": info["frames"],
                "cadence_ps": info["cadence_ps"],
                "path": path,
                "topology": rel(f"histories/{solvent}/wet/parent.cif.gz"),
                "sha256": r["sha256"],
            }
        )
    check(
        len(dcds) == 44 and sum(int(x["frames"]) for x in dcds) == 1096,
        "Wet frame or DCD count differs",
    )
    yield (
        WET + "/segments.csv",
        sorted(dcds, key=lambda r: (r["solvent"], float(r["first_absolute_ps"]))),
    )
    index = root / DRY / "supplement-index"

    def framepath(location, src):
        if location == "integrated-core":
            return rel(src)
        check(location == "supplement", f"Unknown frame location {location}")
        return rel("supplemental-local/drying/" + src, "rc1-full")

    frames = []
    for file in ("frames.csv", "source-equivalents-and-holds.csv"):
        for r in rows(index / file):
            p = framepath(r["location"], r["file"])
            role = r.get("status") or r["representation"]
            check(
                (allpaths[p]["bytes"], allpaths[p]["sha256"]) == (r["bytes"], r["sha256"]),
                f"Drying digest or byte count differs for {p}",
            )
            frames.append(
                {
                    "solvent": r["solvent"],
                    "time_ps": r["time_ps"],
                    "record": role,
                    "atoms": r["atoms"],
                    "solvent_remaining": r["solvent_remaining"],
                    "path": p,
                    "topology": rel("histories/" + r["solvent"] + "/wet/parent.cif.gz"),
                    "sha256": r["sha256"],
                    "alternate_of_sha256": r.get("corresponding_archived_frame_sha256", ""),
                }
            )
    check(
        len(frames) == 4589 and len({r["path"] for r in frames}) == 4588,
        "Drying frame or distinct path count differs",
    )
    yield (
        DRY + "/frames.csv",
        sorted(frames, key=lambda r: (r["solvent"], float(r["time_ps"]), r["record"])),
    )
    holds = []
    for r in rows(index / "fixed-composition-holds.csv"):
        p = framepath(r["location"], r["local_payload"]) if r["local_payload"] else ""
        if p:
            check(
                allpaths[p]["sha256"] == r["coordinate_sha256"],
                f"Hold digest mismatch for {p}",
            )
        holds.append(
            {
                "solvent": r["solvent"],
                "time_ps": r["time_ps"],
                "segment": r["segment"],
                "remaining": r["remaining"],
                "path": p,
                "status": "coordinates" if p else "metadata only",
                "coordinate_sha256": r["coordinate_sha256"],
            }
        )
    check(
        len(holds) == 1200 and sum(bool(r["path"]) for r in holds) == 4,
        "Inconsistent hold coverage",
    )
    yield DRY + "/hold-coverage.csv", holds
    sites = rows(root / ACC / "site_accessibility/sites.csv")
    measure = [
        "solvent",
        "original_PCDA_id0",
        "chain_id1",
        "repeat1",
        "carbonyl_O_map",
        "COOH_area_nm2",
        "area_lowres_nm2",
        "exposed",
        "film_OH_donor_ids0",
    ]
    exposure = [{k: r[k] for k in measure} for r in sites]
    check(
        all(
            (float(r["COOH_area_nm2"]) > 0.10)
            == (float(r["area_lowres_nm2"]) > 0.10)
            == bool(int(r["exposed"]))
            for r in sites
        ),
        "Exposure classification disagrees at one grid resolution",
    )
    yield ACC + "/COOH_exposure/per-site.csv", exposure
    exp = []
    prep = []
    maps = []
    specs = {r["solvent"]: r for r in rows(root / FILM / "specimens.tsv", "\t")}
    oxygens = _verified_oxygens(root, specs, sites)
    counters = rows(root / SCREEN / "comparative_statistics/summary.csv")
    for s in SOLVENTS:
        wet = read(root / WET / s / "selection.json")
        spec = specs[s]
        picked = [r for r in exposure if r["solvent"] == s]
        check(
            len(picked) == int(spec["retained_original_PCDA"]),
            f"Incorrect repeat count for {s}",
        )
        e = sum(int(r["exposed"]) for r in picked)
        exp.append(
            {
                "solvent": s,
                "sites": len(picked),
                "exposed": e,
                "fraction": e / len(picked),
                "median_area_nm2": median(float(r["COOH_area_nm2"]) for r in picked),
            }
        )
        chain = read(root / FILM / s / "frozen-assignment.json")["chains"]
        sample = [r for r in counters if r["film"] == s]
        check(len(sample) == 4, f"Expected four salts for {s}")
        prep.append(
            dict(
                solvent=s,
                wet_free_ns=wet["free_time_ns"],
                wet_source_segment=wet["source_segment"],
                wet_source_frame0_or_state=wet["source_frame0"],
                film_parent_ps=spec["parent_time_ps"],
                endpoint="time cap" if s == "ethanol" else "post-hold",
                residual_solvent=spec["residual_solvent_in_parent"],
                tetramers=spec["retained_tetramers"],
                cooh=len(picked),
                exposed=e,
                **{
                    k: sum(int(r[k]) for r in sample)
                    for k in [
                        "encounters",
                        "hits",
                        "misses",
                        "direct_encounters",
                        "directional_encounters",
                    ]
                },
                wet_coordinates=rel(f"histories/{s}/wet/parent-coordinates.npz"),
                dry_coordinates=rel(f"films/{s}/native-endpoint.npz"),
                film_coordinates=rel(f"films/{s}/as-placed.npz"),
            )
        )
        for r in picked:
            pid = r["original_PCDA_id0"]
            ch, rp = int(r["chain_id1"]), int(r["repeat1"])
            check(
                chain[ch - 1]["chain"] == ch and chain[ch - 1]["original_ids0"][rp - 1] == int(pid),
                f"Quartet identity mismatch for {s} chain {ch} repeat {rp}",
            )
            for role in ("carbonyl", "hydroxyl"):
                o = oxygens[s, pid, role]
                check(
                    (o["chain_id1"], o["repeat1"]) == (str(ch), str(rp)),
                    f"Inconsistent oxygen chain or repeat for {s} PCDA {pid}",
                )
                if role == "carbonyl":
                    check(
                        o["atom_map"] == r["carbonyl_O_map"],
                        f"Incorrect carbonyl map for {s} PCDA {pid}",
                    )
                maps.append(
                    dict(
                        **o,
                        wet_source_segment=wet["source_segment"],
                        wet_source_frame0_or_state=wet["source_frame0"],
                        wet_free_ns=wet["free_time_ns"],
                        film_parent_time_ps=spec["parent_time_ps"],
                        area_nm2=r["COOH_area_nm2"],
                        exposed=r["exposed"],
                    )
                )
    yield ACC + "/COOH_exposure/by-film.csv", exp
    yield META + "/provenance/specimen-lineage.csv", prep
    yield META + "/atom_maps/oxygen-lineage.csv", maps
    lookup = {(r["solvent"], r["original_PCDA_id0"], r["oxygen_role"]): r for r in maps}
    contacts = []
    for r in rows(root / SCREEN / "contact_analysis/mapped-contacts.csv"):
        m = lookup[r["film"], r["original_PCDA_id0"], r["oxygen_role"]]
        check(
            r["oxygen_map"] == m["atom_map"]
            and all(r[k] == m[k] for k in ("chain_id1", "repeat1")),
            f"Contact atom identity mismatch for {r['id']}",
        )
        contacts.append(
            dict(id=r["id"], drug=r["drug"], cation=r["cation"], directional=r["directional"], **m)
        )
    check(
        len(contacts) == 154 and len({c["id"] for c in contacts}) == 140,
        "Oxygen and incident-unit contact counts differ",
    )
    check(
        sum(r["directional"] == "True" for r in contacts) == 11,
        "Directional contact count differs",
    )
    yield META + "/atom_maps/contact-lineage.csv", contacts
    addr = []
    for s in SOLVENTS:
        for f in ("native-atom-map.tsv.gz", "product-atom-map.tsv.gz", "quartet-disposition.tsv"):
            p = rel("films/" + s + "/" + f)
            addr.append({"solvent": s, "file": f, "path": p, "sha256": allpaths[p]["sha256"]})
    yield META + "/atom_maps/map-files.csv", addr


def render(data):
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    return out.getvalue().encode("utf-8")


def verify(root, output):
    """Regenerate all nine linked tables. Compare bytes before exporting the copies."""
    output = external_output(output, root)
    output.mkdir(parents=True)
    counts = {}
    for name, data in tables(root):
        raw = render(data)
        check(raw == (root / name).read_bytes(), f"Index mismatch {name}")
        path = output / name
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(raw)
        counts[name] = len(data)
    check(len(counts) == 9, "Missing indexes")
    return counts
