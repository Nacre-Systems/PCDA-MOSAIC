"""Trace and reconstruct the SPADES dry specimens without importing a molecular engine."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from reproducibility.paths import external_output

from .geometry import e_deviations, placed_coordinates, rigid_fit
from .lineage import check_quartets, mapped_parent, parent_atoms, rows
from .model import Tetramer, _check, load_tetramer, verify_system

_COHORT = {"chloroform": 30, "acetone": 27, "thf": 20, "ethanol": 27}


@dataclass(frozen=True)
class Film:
    """Rows follow chain_ids1. Atom columns follow the template's chemical order."""

    solvent: str
    template: Tetramer
    chain_ids1: np.ndarray
    original_ids0: np.ndarray
    identity_ledger: np.ndarray
    unwrapped_parent_nm: np.ndarray
    positions_nm: np.ndarray
    cell_lengths_nm: np.ndarray
    omitted_chain_ids1: tuple[int, ...]
    omitted_solvent: list
    e_deviations_deg: np.ndarray
    summary: dict


def _arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _specimens(root):
    records = rows(root / "03_virtual_polymerization" / "specimens.tsv")
    by_name = {row["solvent"]: row for row in records}
    _check(len(records) == len(by_name) and set(by_name) == set(_COHORT), "film cohort")
    return by_name


def _positions(template, fit, frame, originals, spec):
    heavy = np.asarray(template.chemistry["site_elements"]) != "H"
    fitted = np.stack([rigid_fit(template.positions_nm, parent, heavy) for parent in originals])
    _check(
        fitted.shape == fit["fitted_nm"].shape and np.max(abs(fitted - fit["fitted_nm"])) < 1e-10,
        "heavy-atom rigid fits",
    )
    _check(
        np.array_equal(
            fit["native_placement_translation_nm"], frame["placement_translations_native_nm"]
        ),
        "placement shift",
    )
    # Keep the archived fit's last floating-point bits for exact coordinate replay.
    xyz = placed_coordinates(
        fit["fitted_nm"],
        fit["native_placement_translation_nm"],
        fit["native_to_dry_translation_nm"],
    )
    _check(
        np.array_equal(xyz, frame["positions_nm"])
        and sha256(xyz.astype("<f8").tobytes()).hexdigest()
        == spec["as_placed_coordinates_f64le_sha256"],
        "placement coordinates",
    )
    _check(
        frame["cell_lengths_nm"].tolist() == spec["cell_lengths_nm"]
        and frame["slab_walls_nm"].tolist() == spec["slab_walls_nm"],
        "cell and walls",
    )
    low, high = frame["slab_walls_nm"]
    _check(low <= xyz[:, :, 2].min() and xyz[:, :, 2].max() <= high, "slab containment")

    a, b = template.bond_indices.T
    lengths = np.linalg.norm(xyz[:, a] - xyz[:, b], axis=-1)
    reference = np.linalg.norm(template.positions_nm[a] - template.positions_nm[b], axis=-1)
    error = float(np.max(np.abs(lengths - reference)))
    _check(error < 1e-10, "template bond geometry")
    deviations = e_deviations(xyz, template.chemistry["site_maps"])
    _check(np.all(deviations <= 15.0), "first through third E links")
    return xyz, error, deviations


def _reconstruct(root, row, template, reference):
    name = row["solvent"]
    folder = root / "03_virtual_polymerization" / name
    spec = json.loads((folder / "specimen.json").read_bytes())
    _check(spec["solvent"] == name, "specimen identity")
    for filename, key in [
        ("native-endpoint.npz", "native_endpoint_sha256"),
        ("as-placed.npz", "as_placed_npz_sha256"),
        ("film-system.xml.gz", "film_system_gz_sha256"),
    ]:
        _check(sha256((folder / filename).read_bytes()).hexdigest() == spec[key], filename)
    frame = _arrays(folder / "as-placed.npz")
    fit = _arrays(folder / "placement.npz")
    native = _arrays(folder / "native-endpoint.npz")
    wet = root / "01_solution_preparation" / name
    atoms, residual = parent_atoms(folder, wet, spec, native, template)
    grouping = json.loads((folder / "frozen-assignment.json").read_bytes())
    _check(
        float(native["time_ps"])
        == grouping["time_ps"]
        == spec["saved_parent_md_time_ps"]
        == int(row["parent_time_ps"])
        and np.array_equal(native["box_vectors_nm"], grouping["box_nm"]),
        "time and native cell",
    )
    chains = frame["chain_ids1"].tolist()
    n = len(chains)
    _check(
        n
        == len(set(chains))
        == spec["retained_tetramers"]
        == int(row["retained_tetramers"])
        == _COHORT[name]
        and set(chains) <= set(range(1, 31))
        and chains == fit["chain_ids1"].tolist(),
        "chain order or count",
    )
    _check(
        [
            int(row[k])
            for k in (
                "residual_solvent_in_parent",
                "retained_original_PCDA",
                "inherited_atoms",
                "added_H",
                "film_atoms",
            )
        ]
        == [len(residual), 4 * n, 276 * n, 4 * n, 280 * n],
        "specimen counts",
    )
    missing = sorted(set(range(1, 31)) - set(chains))
    _check(
        missing == spec["omitted_chain_ids1"] == list(map(int, row["omitted_chain_ids1"].split())),
        "omitted tetramers",
    )
    ids, images = check_quartets(
        folder, native, atoms, grouping, chains, spec["last_rejected_chain_id1"]
    )
    _check(
        np.array_equal(frame["original_ids0"], ids[np.asarray(chains) - 1]), "retained parent IDs"
    )
    _check(frame["atom_maps"].tolist() == template.chemistry["site_maps"], "map order")
    originals = mapped_parent(folder, atoms, template, native, frame, fit, ids, images)
    xyz, error, deviations = _positions(template, fit, frame, originals, spec)
    verify_system(
        folder / "film-system.xml.gz",
        n,
        template,
        frame["cell_lengths_nm"],
        spec["topology"],
        reference,
    )
    summary = {
        "chains": n,
        "repeats": 4 * n,
        "inherited_atoms": 276 * n,
        "added_H": 4 * n,
        "excluded_solvent_molecules": len(residual),
        "omitted_chain_ids1": missing,
        "E_links": 3 * n,
        "max_E_deviation_deg": float(deviations.max()),
        "max_bond_length_difference_from_SDF_nm": error,
        "placement_error_nm": 0.0,
        "unwrapped_source_error_nm": 0.0,
        "max_per_atom_charge_difference_e": 0.0,
    }
    return Film(
        name,
        template,
        frame["chain_ids1"],
        frame["original_ids0"],
        frame["identity_ledger"],
        originals,
        xyz,
        frame["cell_lengths_nm"],
        tuple(missing),
        residual,
        deviations,
        summary,
    )


def reconstruct(root: Path, solvent: str) -> Film:
    """Recover a verified as-placed specimen using the solvent key in specimens.tsv."""
    root = Path(root).resolve(strict=True)
    if solvent not in _COHORT:
        raise ValueError(f"Unknown solvent {solvent!r}")
    return _reconstruct(root, _specimens(root)[solvent], load_tetramer(root), {})


def verify(root: Path, output: Path) -> dict:
    """Audit all four specimens, comparing XML parameters across all copies."""
    root = Path(root).resolve(strict=True)
    output = external_output(output, root)
    if output.exists():
        raise FileExistsError(output)
    template = load_tetramer(root)
    reference = {}
    results = {
        name: _reconstruct(root, row, template, reference).summary
        for name, row in _specimens(root).items()
    }
    totals = {
        k: sum(r[k] for r in results.values())
        for k in ("chains", "repeats", "inherited_atoms", "added_H", "E_links")
    }
    scope = (
        "Reconstruction from saved fits and image ledgers. XML charges and connectivity checked "
        "against the model. Remaining XML parameters checked for copy consistency."
    )
    report = {"status": "PASS", "totals": totals, "specimens": results, "scope": scope}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "films.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    return report
