"""Replay and verify the SPADES whole-acid exposure and upper-side access records."""

import csv
import gzip
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from reproducibility.paths import external_output

from .geometry import (
    TARGET_N_O_NM,
    _bank,
    _check_witness,
    _compile_kernel,
    _exposed,
    _film_donors,
    _image,
    _sasa,
    _sweep,
)

# The original panel sealed the salt geometry, four coordinate files and
# four force-field archives. The bond and atom tables come from RC1.
SALT_SHA = {
    "probe-templates.json": "dea6a741a05ddfcb5e5d5abb05a75600594988994b25b271ee5bf6f574902017",
    "salt-atoms.csv": "3c76e878fd8cf86739977b753e051d85790639a631a5bb4def9bf16aa7f5c734",
    "salt-bonds.csv": "d2b554bf35aa83d2a89722d8d9606ff6be05688c5b5de8519f81c060754b2daa",
}
FILM_SHA = {
    "chloroform": (
        "b706a9fe68e0cd0c688a610df6ca667c82e57b50d7aba06e8edee059e4c5d4d0",
        "ffedec94b10785d3d7d414fe11560549477c43dbda980525ecfd3e9144659f28",
    ),
    "acetone": (
        "cd3dc1ddeaa0e48bbbecd0f5335878d517d431db0690c9c05c3d9182b4a24a23",
        "e0d8f58142ed2a9912ffe2a406b90d72e26c504bbf07e23bfbdf875c7643d380",
    ),
    "thf": (
        "b1a8dd11bae779775900aa7a8e3076c596e612eef06e602209cccd9c30f572ef",
        "3d8d2b7afe2c515859cf84025ce54ce8c39d701e7efcc43de8ad6193b697b029",
    ),
    "ethanol": (
        "86ef343366811ec5fe72f355da29ac4f02172551d54665d0cbf205b1d3502811",
        "a047c3bbcd965a96ae9fc0ca35c8bd5c6d35fd5fffb1edb879039ecd490b450c",
    ),
}
SEAL_SHA = "111e7013d5f537124a73925a6170279f2ecc70f2a04ec729a52f3068f9e21233"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(path, digest):
    require(sha(path) == digest, f"Unexpected SHA-256 for {path.name}")


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def templates(folder):
    for name, digest in SALT_SHA.items():
        pin(folder / name, digest)
    probes = json.loads((folder / "probe-templates.json").read_bytes())
    atoms, bonds = rows(folder / "salt-atoms.csv"), rows(folder / "salt-bonds.csv")
    for i, p in enumerate(probes):
        key = f"salt_{i}"
        records = [a for a in atoms if a["bank"] == key]
        require([int(a["atom0"]) for a in records] == list(range(len(p["mass_Da"]))), key)
        require(sum(int(a["formal_charge"]) for a in records) == 0, key)
        for name in ("mass_Da", "sigma_nm"):
            require([float(a[name]) for a in records] == p[name], key)
        require(
            [[float(a[k]) for k in ("x_nm", "y_nm", "z_nm")] for a in records] == p["xyz_nm"], key
        )
        for lab, cation in zip(p["labels"], p["cations"], strict=True):
            n = cation["protonated_N0"]
            require(
                records[n]["component"] == lab
                and records[n]["element"] == "N"
                and int(records[n]["formal_charge"]) == 1,
                key,
            )
            # Recover the explicit H neighbours in saved order, without a SMILES reimport.
            hydrogen = []
            for b in bonds:
                if b["bank"] != key:
                    continue
                a, z = int(b["atom0_a"]), int(b["atom0_b"])
                if n in (a, z):
                    h = z if a == n else a
                    if records[h]["element"] == "H":
                        require(records[h]["component"] == lab and float(b["order"]) == 1, key)
                        hydrogen.append(h)
            require(len(hydrogen) in (2, 3), key)
            yield p, lab, *_bank(p, n, hydrogen)


def _film(root, solvent, xyz_sha, system_sha):
    """Link every COOH to one retained PCDA and recover all atom sizes."""
    folder = root / "03_virtual_polymerization" / solvent
    f, s = folder / "as-placed.npz", folder / "film-system.xml.gz"
    pin(f, xyz_sha)
    pin(s, system_sha)
    geo = json.loads((folder / "specimen.json").read_bytes())
    require(
        geo["solvent"] == solvent
        and geo["as_placed_npz_sha256"] == xyz_sha
        and geo["film_system_gz_sha256"] == system_sha,
        solvent,
    )
    with np.load(f, allow_pickle=False) as arr:
        xyz = arr["positions_nm"].reshape(-1, 3)
        meta = arr["identity_ledger"].reshape(-1)
        box = arr["cell_lengths_nm"]
        maps = arr["atom_maps"]
        original = arr["original_ids0"].ravel()
        chain = np.repeat(arr["chain_ids1"], 4)
        nchain = len(chain) // 4
    require(
        hashlib.sha256(xyz.astype("<f8").tobytes()).hexdigest()
        == geo["as_placed_coordinates_f64le_sha256"],
        "Coordinate hash",
    )
    with gzip.open(s) as stream:
        nb = ET.parse(stream).find("./Forces/Force[@type='NonbondedForce']/Particles")
        sig = np.array([float(k.get("sig")) for k in nb])
    require(
        xyz.shape == (len(sig), 3)
        and len(sig) == len(meta) == nchain * 280
        and box.shape == (3,)
        and min(box[:2]) > 1,
        solvent,
    )
    pos = {m: i for i, m in enumerate(maps)}
    acids = np.array(
        [
            [i * len(maps) + pos[r * 100 + k] for k in (24, 1, 2, 69)]
            for i in range(nchain)
            for r in range(1, 5)
        ]
    )
    require(
        (meta[acids]["element"] == [6, 8, 8, 1]).all()
        and (meta[acids]["parent_id0"] == original[:, None]).all(),
        "Acid mapping",
    )
    return xyz, meta, box, original, chain, sig, acids


def _recompute(root, paths):
    banks = list(templates(root / "05_analyte_encounters/analyte_models"))
    require(len(banks) == 8, "Expected eight donor arms across seven intact salt templates")
    site_rows, counts, witnesses = [], [], []
    for solvent, hashes in FILM_SHA.items():
        xyz, meta, box, original, chain, sig, acids = _film(root, solvent, *hashes)
        els = meta["element"]
        area = _sasa(xyz, els, acids, box)
        carbon, oh, oxygen, hydrogen = xyz[acids].transpose(1, 0, 2)
        outward = np.ascontiguousarray(_image(oxygen - carbon, box))
        target = np.ascontiguousarray(oxygen)
        acid_hb = _film_donors(oh, oxygen, hydrogen, box)
        exposed = _exposed(area[:, 1])
        level = [
            {
                "solvent": solvent,
                "original_PCDA_id0": int(original[i]),
                "chain_id1": int(chain[i]),
                "repeat1": i % 4 + 1,
                "carbonyl_O_map": int(meta[acids[i, 2]]["map"]),
                "COOH_area_nm2": float(area[i, 1]),
                "area_lowres_nm2": float(area[i, 0]),
                "exposed": int(exposed[i]),
                "film_OH_donor_ids0": " ".join(map(str, original[acid_hb[i]])),
            }
            for i in range(len(oxygen))
        ]
        # Target every site, including acids below the area threshold.
        drug_masks = {}
        for p, lab, order, poses, dirs, keys in banks:
            drug = p["drug"]
            floors = np.maximum(
                0.35 * (np.array(p["sigma_nm"])[order, None] + sig),
                0.25 * ((np.array(p["mass_Da"])[order, None] > 2) & (els != 1)),
            )
            nn, wi = _sweep(paths, xyz, box, floors, target, outward, dirs, poses)
            positive = nn > 0
            drug_masks[drug] = drug_masks.get(drug, np.zeros(len(oxygen), bool)) | positive
            for i, site in enumerate(level):
                site[drug + " " + lab + " clear_poses"] = int(nn[i])
                if positive[i]:
                    g = wi[i]
                    hi, j, roll = keys[g]
                    h = np.where(order == hi)[0].item()
                    margin, angle = _check_witness(poses[g], oxygen[i], h, floors, box, xyz)
                    witnesses.append(
                        {
                            "solvent": solvent,
                            "original_PCDA_id0": int(original[i]),
                            "drug": drug,
                            "cation": lab,
                            "probe_donor_H_index0": hi,
                            "direction_index0": j,
                            "roll_deg": roll,
                            "angle_at_H_deg": angle,
                            "N_O_nm": TARGET_N_O_NM,
                            "min_path_steric_margin_nm": margin,
                        }
                    )
        any_fit = np.logical_or.reduce(list(drug_masks.values()))
        low = _exposed(area[:, 0])
        counts.append(
            dict(
                solvent=solvent,
                COOH=len(original),
                exposed=int(exposed.sum()),
                lowres_exposed=int(low.sum()),
                exposure_disagreements=int(np.count_nonzero(exposed != low)),
                exposed_fits_any=int(np.sum(any_fit & exposed)),
                any_fit_all_sites=int(any_fit.sum()),
                exposed_has_film_OH_donor=int((exposed & acid_hb.any(axis=1)).sum()),
                **{d: int((exposed & m).sum()) for d, m in drug_masks.items()},
            )
        )
        site_rows.extend(level)
    return {"sites.csv": site_rows, "summary.csv": counts, "witnesses.csv": witnesses}


def verify_table(saved, output, data):
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    expected, observed = rows(saved), rows(output)
    require(list(observed[0]) == list(expected[0]), saved.name)
    # Report exact-byte status separately. These bounds concern only CSV
    # arithmetic roundoff, never classification cutoffs or witness choice.
    tolerance = {
        "COOH_area_nm2": 1e-12,
        "area_lowres_nm2": 1e-12,
        "min_path_steric_margin_nm": 1e-12,
        "N_O_nm": 1e-12,
        "angle_at_H_deg": 1e-5,
    }  # acos is ill-conditioned near 180 degrees
    diffs = {}
    for i, (a, b) in enumerate(zip(observed, expected, strict=True), start=2):
        for k in a:
            where = f"{saved.name} line {i} field {k}"
            if k in tolerance:
                err = abs(float(a[k]) - float(b[k]))
                require(err <= tolerance[k], where)
                diffs[k] = max(diffs.get(k, 0), err)
            else:
                require(a[k] == b[k], where)
    return {
        "rows": len(data),
        "byte_identical": sha(saved) == sha(output),
        "sha256": sha(output),
        "max_abs_difference": diffs,
    }


def verify(root: Path, output: Path) -> dict:
    """Read SPADES, regenerate the three site tables and return their verification report.

    The output directory must be new and outside the dataset. A failure leaves
    any partial output for review. No input script or library is executed.
    """
    root = Path(root).resolve(strict=True)
    out = external_output(output, root)
    require(not out.exists() and not Path(output).is_symlink(), "Use a fresh output directory")
    original = root / "04_functional_group_accessibility/site_accessibility"
    seal = original / "evidence-seal.json"
    pin(seal, SEAL_SHA)
    for name, digest in json.loads(seal.read_bytes()).items():
        pin(original / name, digest)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="paths-", dir=out) as tmp:
        paths = _compile_kernel(Path(tmp))
        data = _recompute(root, paths)
    tables = {
        name: verify_table(original / name, out / name, values) for name, values in data.items()
    }
    report = {
        "status": "PASS",
        "tables": tables,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "archived_library_loaded": False,
        "exposed": sum(r["exposed"] for r in data["summary.csv"]),
        "exposed_with_fit": sum(r["exposed_fits_any"] for r in data["summary.csv"]),
        "all_sites_with_fit": sum(r["any_fit_all_sites"] for r in data["summary.csv"]),
        "exposure_disagreements": sum(r["exposure_disagreements"] for r in data["summary.csv"]),
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    with (out / "access-verification.json").open("x", encoding="utf-8") as dest:
        dest.write(text + "\n")
    return report
