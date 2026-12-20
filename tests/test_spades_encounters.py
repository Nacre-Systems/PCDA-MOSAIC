"""Synthetic geometry, denominator and path-safety checks for the SPADES scorer."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyte_encounters import verify
from analyte_encounters._common import DRUGS, FILMS
from analyte_encounters.geometry import Slab, scan, sphere_roots, verify_segment
from analyte_encounters.replay import _check_cations, _window
from analyte_encounters.statistics import calculate, proportion


class EncounterGeometryTests(unittest.TestCase):
    def setUp(self):
        self.slab = Slab(
            np.array([[0.0, 0.0, 0.0], [3.0, 3.0, 0.0]]),
            [10, 10, 10],
            np.array([16.0, 16.0]),
            np.array([0.15, 0.15]),
            [{"map": 102}, {"map": 101}],
            [
                {
                    "carbonyl_O0": 0,
                    "hydroxyl_O0": 1,
                    "original_PCDA_id0": 27,
                    "chain1": 19,
                    "repeat1": 1,
                }
            ],
        )
        self.component = {
            "cations": [{"heavy0": [0], "protonated_N0": 0, "hydrogens0": [1], "label": "R"}],
            "counter": [2],
        }
        self.template = {"mass_Da": [14.0, 1.0, 35.0], "sigma_nm": [0.15, 0.15, 0.15]}
        self.down = np.array([0.0, 0.0, -1.0])

    def score(self, coords):
        args = (self.slab, np.array(coords, dtype=float), self.down, self.template, self.component)
        result = scan(*args)
        verify_segment(*args, *result)
        return result

    def test_carbonyl_across_lateral_image(self):
        first, stop, blocker, visits = self.score([[10, 0, 1], [10, 0, 0.9], [6, 6, 1]])
        self.assertAlmostEqual(first[0], 0.60)
        self.assertAlmostEqual(stop, 0.75)
        self.assertEqual(blocker, (0, 0, 0.25))
        self.assertEqual(set(visits), {(0, 0)})
        site = visits[0, 0]
        self.assertEqual((site["oxygen_map"], site["original_PCDA_id0"]), (102, 27))
        self.assertAlmostEqual(site["first_direct_nm"], 0.65)
        self.assertTrue(site["directional"])
        self.assertAlmostEqual(site["best_angle_deg"], 180.0)

    def test_hydroxyl_is_direct_only(self):
        _, _, _, visits = self.score([[3, 3, 1], [3, 3, 0.9], [6, 6, 1]])
        self.assertFalse(visits[0, 1]["directional"])
        self.assertIsNone(visits[0, 1]["best_angle_deg"])

    def test_wrong_donor_angle_is_direct_only(self):
        _, _, _, visits = self.score([[0, 0, 1], [0.1, 0, 1], [6, 6, 1]])
        self.assertFalse(visits[0, 0]["directional"])
        self.assertLess(visits[0, 0]["best_angle_deg"], 150.0)

    def test_counterion_can_stop_a_miss(self):
        first, stop, blocker, visits = self.score([[0, 0, 2], [0, 0, 1.9], [0, 0, 1]])
        self.assertTrue(np.isinf(first[0]))
        self.assertAlmostEqual(first[-1], 0.6)
        self.assertEqual(blocker, (2, 0, 0.25))
        self.assertAlmostEqual(stop, 0.75)
        self.assertFalse(visits)

    def test_tangent_to_distance_cutoff(self):
        rel = np.array([[0.35, 0, 0.5], [np.nextafter(0.35, 1), 0, 0.5]])
        h2, lo, hi = sphere_roots(rel, self.down, 0.35)
        self.assertEqual(h2[0], 0)
        self.assertLess(h2[1], 0)
        self.assertEqual(lo[0], hi[0])

    def test_reject_non_descending(self):
        with self.assertRaisesRegex(ValueError, "downward"):
            scan(self.slab, np.zeros((3, 3)), -self.down, self.template, self.component)

    def test_sulfate_cations_have_separate_lower_exits(self):
        cats = [
            {
                "cation": k,
                "outcome": "miss",
                "first_hit_travel_nm": "",
                "by_10nm": w,
                "direct_sites0": "",
                "directional_sites0": "",
            }
            for k, w in [("R", "unresolved"), ("S", "miss")]
        ]
        component = {"cations": [{"heavy0": [0], "label": "R"}, {"heavy0": [1], "label": "S"}]}
        pose = np.array([[0, 0, 9.4], [0, 0, 8.9]])
        result = _check_cations(
            {"id": "sulfate"}, cats, component, np.full(3, np.inf), 10.4, {}, pose, self.down, 0
        )
        self.assertEqual(result, "unresolved")
        self.assertEqual(_window(10.0, 10.5), "hit")
        self.assertEqual(_window(np.inf, 10.0), "miss")


class EncounterStatisticsTests(unittest.TestCase):
    def test_unobserved_conditional_rate_is_blank(self):
        self.assertEqual(proportion(0, 0), ("", "", ""))
        self.assertEqual(proportion(0, 1)[1], 0)
        self.assertEqual(proportion(1, 1)[2], 1)
        with self.assertRaises(ValueError):
            proportion(2, 1)

    def test_incident_salt_counted_once_for_two_oxygens_and_two_cations(self):
        sites = []
        units = []
        contacts = []
        for f in FILMS:
            sites.append(
                dict(
                    solvent=f,
                    original_PCDA_id0="0",
                    chain_id1="1",
                    repeat1="1",
                    COOH_area_nm2="0.2",
                    exposed="1",
                    **{f"{d} {l} clear_poses": "0" for d in DRUGS for l in "RS"},
                )
            )
            for d in DRUGS:
                hit = d == DRUGS[-1] and f == FILMS[0]
                units.append(
                    {
                        "id": f + d,
                        "trial": "1",
                        "film": f,
                        "drug": d,
                        "outcome": "hit" if hit else "miss",
                        "direct": str(hit),
                        "directional": str(hit),
                    }
                )
                if hit:
                    for cation, role in [("R", "carbonyl"), ("S", "hydroxyl")]:
                        contacts.append(
                            {
                                "id": f + d,
                                "trial": "1",
                                "film": f,
                                "drug": d,
                                "cation": cation,
                                "original_PCDA_id0": "0",
                                "oxygen_role": role,
                                "directional": str(role == "carbonyl"),
                            }
                        )
        tables, summary = calculate(sites, units, contacts, 1)
        self.assertEqual(summary["encounters"], 16)
        self.assertEqual(summary["oxygen_records"], 2)
        self.assertEqual(summary["direct"], 1)
        self.assertEqual(summary["directional"], 1)
        self.assertEqual(sum(r["direct_encounters"] for r in tables["mapped-site-rates.csv"]), 1)
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            calculate(sites, units[1:], contacts, 1)

    def test_output_must_be_fresh_and_external(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "root"
            core = base / "core"
            root.mkdir()
            core.mkdir()
            for source in (root, core):
                with self.assertRaisesRegex(ValueError, "outside"):
                    verify(root, core, source / "output")
                self.assertFalse((source / "output").exists())
            with self.assertRaises(FileExistsError):
                verify(root, core, base)
