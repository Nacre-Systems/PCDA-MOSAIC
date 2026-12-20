"""Compare PCDA MOSAIC's neat-solvent XML templates with the four saved SPADES wet Systems.

Only one copy of each small template is resident. The archived System is parsed
as a stream. No engine is imported, and no coordinates or forces are generated.
"""

import gzip
import zlib
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from .integrity import check, read

SOLVENTS = {"chloroform": "CLF", "acetone": "ACE", "thf": "THF", "ethanol": "ETO"}
TERMS = {
    "Bond": "bonds",
    "Angle": "angles",
    "Torsion": "torsions",
    "Constraint": "constraints",
    "Exception": "exceptions",
}
INDICES = {"p1", "p2", "p3", "p4"}


def _records(depth, groups, species):
    """Emit terms in species, molecule and template order, including empty groups."""
    offset = 0
    for group, (copies, template) in zip(groups, species, strict=True):
        size = len(template.find("Particles"))
        rows = []
        for term in group:
            keys = INDICES.intersection(term.attrib)
            indices = {k: int(term.get(k)) for k in keys}
            check(
                not len(term) and all(0 <= i < size for i in indices.values()),
                f"Invalid template term {term.tag}",
            )
            rows.append((term.tag, term.attrib, indices))
        for _ in range(copies):
            for tag, params, indices in rows:
                if indices:
                    params = params.copy()
                    for name, index in indices.items():
                        params[name] = str(offset + index)
                yield depth, tag, params
            offset += size


def _expected(sample, species):
    """The default System box is the input box, independent of the NPT parent frame."""
    first = species[0][1]
    yield 0, "System", first.attrib
    yield 1, "PeriodicBoxVectors", {}
    for i, axis in enumerate("ABC"):
        yield 2, axis, {k: sample["box_nm"][i] if j == i else 0 for j, k in enumerate("xyz")}
    for section in ("Particles", "Constraints"):
        yield 1, section, {}
        yield from _records(2, [t.find(section) for _, t in species], species)
    wet = sample["wet"]
    yield 1, "Forces", {}
    for forces in zip(*(t.find("Forces") for _, t in species), strict=True):
        attrs = forces[0].attrib.copy()
        check(
            all(f.tag == "Force" and f.attrib == attrs for f in forces),
            "Incompatible template forces",
        )
        if attrs["type"] == "NonbondedForce":
            # Only the condensed-phase settings change during wet assembly.
            attrs.update(
                method="4",
                useSwitchingFunction="1",
                cutoff=wet["cutoff_nm"],
                switchingDistance=wet["switch_nm"],
                ewaldTolerance=wet["ewald_tolerance"],
                dispersionCorrection="1" if wet.get("dispersion_correction", True) else "0",
            )
        yield 2, "Force", attrs
        for groups in zip(*forces, strict=True):
            check(
                all(g.tag == groups[0].tag and not g.attrib for g in groups),
                "Incompatible template force groups",
            )
            yield 3, groups[0].tag, {}
            yield from _records(4, groups, species)
    yield (
        2,
        "Force",
        {
            "type": "CMMotionRemover",
            "name": "CMMotionRemover",
            "version": "1",
            "forceGroup": "0",
            "frequency": str(wet["com_frequency"]),
        },
    )


class _Compare:
    """Match ordered XML elements and depth without retaining the parsed tree."""

    def __init__(self, expected):
        self.expected = expected
        self.depth = 0
        self.counts = Counter()

    def start(self, tag, attrs):
        depth, name, params = next(self.expected, (None, None, None))
        if tag != name or self.depth != depth:
            raise ValueError(f"Expected {name} at depth {depth}, found {tag} at {self.depth}")
        # JSON box dimensions and wet controls are numbers. Serialized molecular
        # parameters remain strings, so even a one-digit difference fails.
        if tag in ("A", "B", "C", "Force"):
            for k, value in params.items():
                if isinstance(value, (int, float)):
                    attrs[k] = float(attrs[k])
        self.counts[tag] += 1
        if attrs != params:
            diff = sorted(k for k in attrs.keys() | params.keys() if attrs.get(k) != params.get(k))
            raise ValueError(f"{tag} record {self.counts[tag]} differs in {', '.join(diff)}")
        self.depth += 1

    def end(self, tag):
        self.depth -= 1

    def doctype(self, *args):
        raise ValueError("Unexpected XML doctype")

    def close(self):
        check(next(self.expected, None) is None, "Missing System elements")
        return self.counts


def _one(folder, solvent, examples):
    sample = read(examples / f"{solvent}.json")
    composition = read(folder / "composition.json")
    check(composition["solvent"] == solvent, "Wrong solvent")
    names = ["PCD", SOLVENTS[solvent]]
    check([s["name"] for s in sample["species"]] == names, "Wrong ordered species")
    check(len(sample["box_nm"]) == 3, "Expected three box dimensions")
    species = []
    counts = {}
    for s in sample["species"]:
        count, name = s["count"], s["name"]
        check(type(count) is int and count > 0, "Invalid species count")
        counts[name] = count
        check(s["template_xml"] == f"templates/{name}.xml", "Wrong template path")
        template = ET.parse(examples / s["template_xml"]).getroot()
        check(
            template.tag == "System"
            and [g.tag for g in template]
            == ["PeriodicBoxVectors", "Particles", "Constraints", "Forces"],
            "Template sections",
        )
        species.append((count, template))
    check(composition["counts"] == {**counts, "HOH": 0}, "Molecule counts differ")
    size = sum(count * len(t.find("Particles")) for count, t in species)
    check(size == composition["particles"], "Particle count differs")
    parser = ET.XMLParser(target=_Compare(_expected(sample, species)))
    with gzip.open(folder / "system.xml.gz", "rb") as stream:
        while block := stream.read(256 * 1024):
            parser.feed(block)
    observed = parser.close()
    check(observed["Particle"] == 2 * size, "Missing mass or nonbonded particle records")
    records = {key: observed[tag] for tag, key in TERMS.items()}
    return {
        "counts": counts,
        "box_nm": sample["box_nm"],
        "particles": size,
        "records": records,
        "interaction_records": sum(records.values()),
    }


def verify(root: Path, examples: Path) -> dict:
    """Read the four saved Systems and return exact per-solvent and combined counts."""
    solvents = {}
    totals = Counter()
    for solvent in SOLVENTS:
        try:
            report = _one(root / "01_solution_preparation" / solvent, solvent, examples)
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            OSError,
            EOFError,
            ET.ParseError,
            zlib.error,
        ) as exc:
            raise ValueError(f"{solvent} wet templates: {exc}") from exc
        solvents[solvent] = report
        totals.update(report["records"])
    return {
        "status": "PASS",
        "solvents": solvents,
        "records": dict(totals),
        "particles": sum(r["particles"] for r in solvents.values()),
        "interaction_records": sum(totals.values()),
    }
