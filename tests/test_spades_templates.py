"""Tiny XML fixtures exercise wet template checks without importing OpenMM."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from reproducibility.templates import verify


def system(solutes, solvents, wet=False):
    """Four-site and two-site fragments. Offsets are specified by the fixture."""
    box = (6, 7, 8) if wet else (2, 2, 2)
    pairs = solutes + solvents
    atoms = "1234" * len(solutes) + "56" * len(solvents)
    masses = "".join(f'<Particle mass="{a}"/>' for a in atoms)
    charges = "".join(f'<Particle eps=".4" q=".{a}" sig=".3"/>' for a in atoms)
    constraints = "".join(f'<Constraint p1="{i}" p2="{i + 1}" d=".1"/>' for i in pairs)
    exceptions = "".join(f'<Exception p1="{i}" p2="{i + 1}" q="0"/>' for i in pairs)
    bonds = "".join(f'<Bond p1="{i}" p2="{i + 1}" k="90"/>' for i in pairs)
    angles = "".join(f'<Angle p1="{i}" p2="{i + 1}" p3="{i + 2}" k="80"/>' for i in solutes)
    torsions = "".join(
        f'<Torsion p1="{i}" p2="{i + 1}" p3="{i + 2}" p4="{i + 3}" k="70"/>' for i in solutes
    )
    settings = (
        (
            'method="4" cutoff="1" switchingDistance=".9" useSwitchingFunction="1" '
            'ewaldTolerance=".0005" dispersionCorrection="1"'
        )
        if wet
        else 'method="0"'
    )
    com = (
        (
            '<Force type="CMMotionRemover" name="CMMotionRemover" version="1" '
            'forceGroup="0" frequency="100"/>'
        )
        if wet
        else ""
    )
    return f"""<System type="System">
        <PeriodicBoxVectors><A x="{box[0]}" y="0" z="0"/><B x="0" y="{box[1]}" z="0"/>
        <C x="0" y="0" z="{box[2]}"/></PeriodicBoxVectors>
        <Particles>{masses}</Particles><Constraints>{constraints}</Constraints>
        <Forces><Force type="NonbondedForce" {settings}><Particles>{charges}</Particles>
        <Exceptions>{exceptions}</Exceptions></Force>
        <Force type="HarmonicBondForce"><Bonds>{bonds}</Bonds></Force>
        <Force type="HarmonicAngleForce"><Angles>{angles}</Angles></Force>
        <Force type="PeriodicTorsionForce"><Torsions>{torsions}</Torsions></Force>
        {com}</Forces></System>"""


class WetTemplateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.root = base / "release"
        self.examples = base / "examples"
        templates = self.examples / "templates"
        templates.mkdir(parents=True)
        (templates / "PCD.xml").write_text(system([0], []))
        self.wet = system([0, 4], [8, 10], wet=True)
        for solvent, code in (
            ("chloroform", "CLF"),
            ("acetone", "ACE"),
            ("thf", "THF"),
            ("ethanol", "ETO"),
        ):
            (templates / f"{code}.xml").write_text(system([], [0]))
            sample = {
                "box_nm": [6, 7, 8],
                "wet": {
                    "cutoff_nm": 1,
                    "switch_nm": 0.9,
                    "ewald_tolerance": 0.0005,
                    "com_frequency": 100,
                },
                "species": [
                    {"name": k, "count": 2, "template_xml": f"templates/{k}.xml"}
                    for k in ("PCD", code)
                ],
            }
            (self.examples / f"{solvent}.json").write_text(json.dumps(sample))
            folder = self.root / "01_solution_preparation" / solvent
            folder.mkdir(parents=True)
            composition = {
                "solvent": solvent,
                "particles": 12,
                "counts": {"PCD": 2, code: 2, "HOH": 0},
            }
            (folder / "composition.json").write_text(json.dumps(composition))
            (folder / "system.xml.gz").write_bytes(gzip.compress(self.wet.encode()))
        self.last = self.root / "01_solution_preparation/ethanol/system.xml.gz"

    def test_counts_multiple_molecules_and_empty_solvent_sections(self):
        result = verify(self.root, self.examples)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["particles"], 48)
        self.assertEqual(result["interaction_records"], 64)
        self.assertEqual(
            result["records"],
            {"bonds": 16, "angles": 8, "torsions": 8, "constraints": 16, "exceptions": 16},
        )
        self.assertEqual(len(result["solvents"]), 4)
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_wrong_particle_parameter_or_shifted_interaction_is_rejected(self):
        for old, new in [
            ('mass="1"', 'mass="2"'),
            ('q=".6"', 'q=".6000001"'),
            ('eps=".4"', 'eps=".5"'),
            ('sig=".3"', 'sig=".9"'),
            ('p4="7"', 'p4="3"'),
            ('p2="11"', 'p2="9"'),
            ('k="90"', 'k="91"'),
            ('k="80"', 'k="81"'),
            ('<Exception p1="8"', '<Exception p1="6"'),
            ('x="6"', 'x="9"'),
            ('y="0"', 'y="1"'),
            ('cutoff="1"', 'cutoff=".9"'),
            ('frequency="100"', 'frequency="9"'),
            ('<Particle mass="2"/>', ""),
            ("</Bonds>", "<Bond/></Bonds>"),
        ]:
            with self.subTest(old=old):
                self.assertIn(old, self.wet)
                self.last.write_bytes(gzip.compress(self.wet.replace(old, new, 1).encode()))
                with self.assertRaisesRegex(ValueError, "ethanol"):
                    verify(self.root, self.examples)

    def test_changed_template_detected_against_unchanged_system(self):
        path = self.examples / "templates/THF.xml"
        path.write_text(path.read_text().replace('q=".5"', 'q="-.5"'))
        with self.assertRaisesRegex(ValueError, "thf.*Particle.*q"):
            verify(self.root, self.examples)

    def test_composition_and_archive_required(self):
        path = self.last.with_name("composition.json")
        original = path.read_text()
        data = json.loads(original)
        data["counts"]["HOH"] = 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Molecule counts"):
            verify(self.root, self.examples)
        path.write_text(original)
        self.last.write_bytes(self.last.read_bytes()[:-4])
        with self.assertRaisesRegex(ValueError, "ethanol"):
            verify(self.root, self.examples)
