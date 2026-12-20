"""Reproduce exposure/contact tables on the original and extended frozen screens.

The two cohorts overlap. Trials 1–200 occur once inside trials 1–1,000 of
each film/salt combination. Wilson intervals describe incident formula units
conditional on the frozen specimens. Each preparation contributes one film.

Adapted from the historical summarize.py. Uses only the Python standard library.
"""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import median

from reproducibility.paths import external_output

from ._common import DRUGS, FILMS, encode, read, require

ACCESS = "04_functional_group_accessibility"
COHORTS = {"original-3200": 200, "final-16000": 1000}


def proportion(k, n):
    """Original 95% Wilson score interval, with blank fields if unobserved."""
    require(0 <= k <= n, "Invalid denominator")
    if not n:
        return "", "", ""
    p = k / n
    z = 1.959963984540054
    a = z * z / n
    mid = (p + a / 2) / (1 + a)
    half = z * sqrt((p * (1 - p) + a / 4) / n) / (1 + a)
    return p, 0.0 if k == 0 else mid - half, 1.0 if k == n else mid + half


def inputs(core, access):
    enc = core / "encounters"
    sites = read(access / "site_accessibility/sites.csv")
    site = {(r["solvent"], r["original_PCDA_id0"]): r for r in sites}
    require(len(site) == len(sites) == 416, "Unexpected acid count")
    require(
        Counter(r["solvent"] for r in sites) == dict(zip(FILMS, [120, 108, 80, 108])),
        "Acid count by film",
    )
    for key, row in site.items():
        require(
            row["exposed"] in ("0", "1")
            and (float(row["COOH_area_nm2"]) > 0.10)
            == (row["exposed"] == "1")
            == (float(row["area_lowres_nm2"]) > 0.10),
            f"Exposure mismatch {key}",
        )
    geometry = read(enc / "sites.csv")
    screened = {(r["film"], r["original_PCDA_id0"]): r for r in geometry}
    require(len(geometry) == 416 and screened.keys() == site.keys(), "Screen site mismatch")
    oxygens = read(core / "films/cooh-oxygen-sites.tsv", "\t")
    maps = {}
    for r in oxygens:
        key = (r["solvent"], r["original_PCDA_id0"])
        role = r["oxygen_role"]
        k = key + (role,)
        require(role in ("carbonyl", "hydroxyl") and k not in maps, f"COOH key {k}")
        require(
            r["chain_id1"] == site[key]["chain_id1"] == screened[key]["chain1"]
            and r["repeat1"] == site[key]["repeat1"] == screened[key]["repeat1"]
            and r["film_index0"] == screened[key][role + "_O0"],
            f"COOH assignment {k}",
        )
        if role == "carbonyl":
            require(r["atom_map"] == site[key]["carbonyl_O_map"], f"Carbonyl assignment {k}")
        maps[k] = r["atom_map"]
    require(len(maps) == 832, "Incomplete oxygen ledger")
    units, contacts = read(enc / "encounter-results.csv"), read(enc / "mapped-contacts.csv")
    by_id = {r["id"]: r for r in units}
    require(len(by_id) == len(units) == 16000 and len(contacts) == 154, "Encounter dimensions")
    for u in units:
        f, d, t = u["film"], u["drug"], int(u["trial"])
        label = "RS" if d == DRUGS[-1] else ("R" if t % 2 else "S")
        require(
            f in FILMS
            and 1 <= t <= 1000
            and u["labels"] == label
            and u["id"] == f"{f}-{DRUGS.index(d) + 1}-{t:03d}"
            and u["outcome"] in ("hit", "miss")
            and all(u[k] in ("True", "False") for k in ("direct", "directional")),
            u["id"],
        )
    for m in contacts:
        u = by_id[m["id"]]
        key = (m["film"], m["original_PCDA_id0"])
        role = m["oxygen_role"]
        require(
            all(m[k] == u[k] for k in ("film", "drug", "trial", "labels"))
            and m["cation"] in tuple(u["labels"])
            and u["outcome"] == "hit"
            and all(site[key][k] == m[k] for k in ("chain_id1", "repeat1"))
            and maps[key + (role,)] == m["oxygen_map"]
            and m["directional"] in ("True", "False")
            and (m["directional"] != "True" or role == "carbonyl"),
            f"Contact {m['id']}",
        )
    baseline = json.loads((enc / "baseline-sha256.json").read_bytes())
    for name, rows in [("encounter-results.csv", units), ("mapped-contacts.csv", contacts)]:
        original = [r for r in rows if int(r["trial"]) <= 200]
        require(
            hashlib.sha256(encode(original)).hexdigest() == baseline[name],
            f"Original trial digest {name}",
        )
    return sites, units, contacts


def calculate(sites, units, contacts, n):
    selected = [u for u in units if int(u["trial"]) <= n]
    mapped = [m for m in contacts if int(m["trial"]) <= n]
    groups = defaultdict(list)
    for u in selected:
        groups[u["film"], u["drug"]].append(u)
    require(
        Counter({g: len(rows) for g, rows in groups.items()})
        == {g: n for g in product(FILMS, DRUGS)},
        "Unbalanced trial counts",
    )

    # Several oxygens and both sulfate cations can contribute to one incident salt.
    seen = defaultdict(set)
    for m in mapped:
        key = (m["film"], m["drug"], m["original_PCDA_id0"])
        labels = ["direct", m["oxygen_role"]]
        if m["directional"] == "True":
            labels.append("directional")
        for label in labels:
            seen[key, label].add(m["id"])
            seen[key[:2], label].add(m["id"])

    ledger, exposure, rates = [], [], []
    for s in sites:
        f, k = s["solvent"], s["original_PCDA_id0"]
        for d in DRUGS:
            counts = {
                name + "_encounters": len(seen[(f, d, k), name])
                for name in ("direct", "carbonyl", "hydroxyl", "directional")
            }
            ledger.append(
                dict(
                    film=f,
                    drug=d,
                    original_PCDA_id0=k,
                    chain1=s["chain_id1"],
                    repeat1=s["repeat1"],
                    whole_COOH_SASA_nm2=s["COOH_area_nm2"],
                    exposed=s["exposed"],
                    R_targeted_pose_found=int(int(s[d + " R clear_poses"]) > 0),
                    S_targeted_pose_found=int(int(s[d + " S clear_poses"]) > 0),
                    independent_salt_encounters=n,
                    **counts,
                )
            )
    for f in FILMS:
        local = [s for s in sites if s["solvent"] == f]
        exposed = [s for s in local if s["exposed"] == "1"]
        fits = sum(
            any(int(s[d + " " + label + " clear_poses"]) > 0 for d, label in product(DRUGS, "RS"))
            for s in exposed
        )
        ids = {m["original_PCDA_id0"] for m in mapped if m["film"] == f}
        dirs = {
            m["original_PCDA_id0"] for m in mapped if m["film"] == f and m["directional"] == "True"
        }
        require(
            ids <= {s["original_PCDA_id0"] for s in exposed}, "Unexposed contact in archived data"
        )
        exposure.append(
            {
                "film": f,
                "mapped_acids": len(local),
                "exposed": len(exposed),
                "exposed_pct": 100 * len(exposed) / len(local),
                "median_whole_COOH_SASA_nm2": median(float(s["COOH_area_nm2"]) for s in local),
                "exposed_with_upper_fit": fits,
                "pct_exposed_with_upper_fit": 100 * fits / len(exposed),
                "distinct_sites_contacted": len(ids),
                "distinct_directional_sites": len(dirs),
            }
        )
        for d in DRUGS:
            g = (f, d)
            hits = {r["id"] for r in groups[g] if r["outcome"] == "hit"}
            direct = {r["id"] for r in groups[g] if r["direct"] == "True"}
            direction = {r["id"] for r in groups[g] if r["directional"] == "True"}
            carbonyl = seen[g, "carbonyl"]
            require(
                direction
                == seen[g, "directional"]
                <= carbonyl
                <= direct
                == seen[g, "direct"]
                <= hits,
                f"Inconsistent encounter IDs {g}",
            )
            for measure, events, denom in (
                ("film_hit_per_encounter", len(hits), n),
                ("direct_COOH_per_encounter", len(direct), n),
                ("carbonyl_contact_per_encounter", len(carbonyl), n),
                ("directional_COOH_per_encounter", len(direction), n),
                ("direct_COOH_per_hit", len(direct), len(hits)),
                ("directional_per_direct_COOH", len(direction), len(direct)),
            ):
                p, lo, hi = proportion(events, denom)
                rates.append(
                    {
                        "film": f,
                        "drug": d,
                        "measure": measure,
                        "events": events,
                        "denominator": denom,
                        "fraction": p,
                        "wilson95_low": lo,
                        "wilson95_high": hi,
                    }
                )
    summary = {
        "trials_per_condition": n,
        "encounters": len(selected),
        "oxygen_records": len(mapped),
        "hits": sum(u["outcome"] == "hit" for u in selected),
        "direct": sum(u["direct"] == "True" for u in selected),
        "directional": sum(u["directional"] == "True" for u in selected),
        "distinct_sites": sum(r["distinct_sites_contacted"] for r in exposure),
        "distinct_directional_sites": sum(r["distinct_directional_sites"] for r in exposure),
    }
    return {
        "film-exposure.csv": exposure,
        "encounter-rates.csv": rates,
        "mapped-site-rates.csv": ledger,
    }, summary


def check_final(enc, tables):
    rates = {(r["film"], r["drug"], r["measure"]): r for r in tables["encounter-rates.csv"]}
    reference = read(enc / "fixed-film-rates.csv")
    require(
        len(reference) == 16
        and {(r["film"], r["drug"]) for r in reference} == set(product(FILMS, DRUGS)),
        "Reference film conditions",
    )
    # Count each salt once. A directional witness can occur by 10 nm even
    # when the best angle over the full path occurs later.
    by_10nm = defaultdict(set)
    for contact in read(enc / "mapped-contacts.csv"):
        key = (contact["film"], contact["drug"])
        early = float(contact["first_direct_nm"]) <= 10.0
        if early:
            by_10nm[key, "direct_by_10nm"].add(contact["id"])
        flag = contact["directional_by_10nm"]
        require(
            flag == "False" or (flag == "True" and early and contact["directional"] == "True"),
            f"Inconsistent 10 nm directional flag for {contact['id']}",
        )
        if flag == "True":
            by_10nm[key, "directional_by_10nm"].add(contact["id"])
    max_difference = 0.0
    for row in reference:
        key = (row["film"], row["drug"])
        for field in ("direct_by_10nm", "directional_by_10nm"):
            require(
                len(by_10nm[key, field]) == int(row[field]),
                f"Saved {field} mismatch for {key}",
            )
        for label, measure in [
            ("hit", "film_hit"),
            ("direct", "direct_COOH"),
            ("directional", "directional_COOH"),
        ]:
            r = rates[row["film"], row["drug"], measure + "_per_encounter"]
            require(
                r["events"] == int(row[label + "_count"])
                and r["denominator"] == int(row["encounters"])
                and r["fraction"] == float(row[label + "_fraction"]),
                "Saved rate mismatch",
            )
            for end in ("low", "high"):
                delta = abs(r["wilson95_" + end] - float(row[label + "_95_" + end]))
                require(delta <= 1e-15, "Wilson comparison failed")
                max_difference = max(max_difference, delta)

    def contacted(rows):
        return Counter(
            (
                r["film"],
                r["drug"],
                r["original_PCDA_id0"],
                r["chain1"],
                r["repeat1"],
                int(r["direct_encounters"]),
                int(r["directional_encounters"]),
            )
            for r in rows
            if int(r["direct_encounters"])
        )

    require(
        contacted(tables["mapped-site-rates.csv"]) == contacted(read(enc / "site-counts.csv")),
        "Mapped site counts differ from saved results",
    )
    return max_difference


def verify_statistics(root: Path, core: Path, dest: Path) -> dict:
    """Compare six source tables and the separate RC1 rate and site summaries."""
    dest = external_output(dest, root, core)
    access = root / ACCESS
    data = inputs(core, access)
    dest.mkdir()
    report = {}
    for cohort, n in COHORTS.items():
        tables, summary = calculate(*data, n)
        if n == 1000:
            summary["max_abs_wilson_difference_vs_rc1"] = check_final(core / "encounters", tables)
        out = dest / cohort
        out.mkdir()
        summary["verified_sha256"] = {}
        for name, rows in tables.items():
            payload = encode(rows)
            (out / name).write_bytes(payload)
            saved = access / "comparative_statistics" / cohort / name
            require((out / name).read_bytes() == payload == saved.read_bytes(), f"{cohort}/{name}")
            summary["verified_sha256"][name] = hashlib.sha256(payload).hexdigest()
        report[cohort] = summary
    report["status"] = "PASS"
    (dest / "statistics-check.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
