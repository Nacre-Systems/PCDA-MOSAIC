"""Explicit sample inputs shared by the four publication methods.

Chemistry belongs in parameter templates and selections, not residue-name branches.
This validates the input contract; each method validates its physical prerequisites.
"""

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


def _positive(value, label, *, integer=False, zero=False):
    valid_type = type(value) is int if integer else type(value) in (int, float)
    if not valid_type or not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{label} must be a finite {'nonnegative' if zero else 'positive'} "
                         f"{'integer' if integer else 'number'}")


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a nonempty string without surrounding whitespace")


def template_path(sample, species, key):
    """Template paths are local to the sample so a copied bundle stays usable."""
    path = Path(species[key])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{species['name']}.{key} must be a relative path inside the sample folder")
    return Path(sample.get("_base_dir", ".")) / path


def validate_sample(data, base_dir=None, check_templates=True):
    """Return an independent validated dict; never edit the caller's input."""
    if not isinstance(data, dict):
        raise ValueError("Sample configuration must be a JSON object")
    sample = copy.deepcopy(data)
    try:
        if type(sample["schema_version"]) is not int or sample["schema_version"] != 1:
            raise ValueError("Only schema_version 1 is supported")
        for key in ("sample_id", "lineage_id"):
            _text(sample[key], key)
        box = sample["box_nm"]
        if not isinstance(box, list) or len(box) != 3:
            raise ValueError("box_nm must contain three orthorhombic lengths")
        for length in box:
            _positive(length, "box_nm")
        sample["_base_dir"] = str(Path(base_dir or sample.get("_base_dir", ".")).resolve())
        species = sample["species"]
        if not isinstance(species, list) or not species:
            raise ValueError("species must be a nonempty list")
        names = set()
        for item in species:
            if not isinstance(item, dict):
                raise ValueError("Each species must be an object")
            _text(item["name"], "species.name")
            if item["name"] in names:
                raise ValueError(f"Duplicate species name: {item['name']}")
            names.add(item["name"])
            if item["role"] not in ("solute", "solvent"):
                raise ValueError("Each species role must be solute or solvent")
            _positive(item["count"], f"{item['name']}.count", integer=True, zero=True)
            for key in ("template_pdb", "template_xml"):
                _text(item[key], key)
                path = template_path(sample, item, key)
                if check_templates and (not path.is_file() or path.stat().st_size == 0):
                    raise ValueError(f"Missing or empty template: {path}")
            selections = item.get("selections", {})
            if not isinstance(selections, dict):
                raise ValueError("selections must map purpose names to atom-name lists")
            for purpose, atoms in selections.items():
                _text(purpose, "selection purpose")
                if not isinstance(atoms, list):
                    raise ValueError(f"{purpose} must be a list of atom names")
                for atom in atoms:
                    _text(atom, f"{purpose} atom")
                if len(set(atoms)) != len(atoms):
                    raise ValueError(f"Duplicate atom names in selection {purpose}")
        if not any(s["role"] == "solute" and s["count"] > 0 for s in species):
            raise ValueError("At least one positive-count solute species is required")
        for key in ("packing", "velocities", "thermostat", "barostat"):
            seed = sample["seeds"][key]
            _positive(seed, f"seeds.{key}", integer=True)
            if seed > 2147483647:
                raise ValueError("Seeds must fit a positive signed 32-bit integer")
        numeric = {
            "wet": ("temperature_K", "pressure_bar", "friction_per_ps", "dt_ps", "cutoff_nm",
                    "switch_nm", "ewald_tolerance", "constraint_tolerance"),
            "drying": ("temperature_K", "friction_per_ps", "dt_ps", "vapor_gap_nm",
                       "vacuum_box_multiplier_z", "collection_interval_ps", "save_interval_ps", "duration_ps"),
            "analysis": ("contact_cutoff_nm", "head_contact_cutoff_nm", "probe_nm", "max_lag_fraction"),
        }
        for stage, keys in numeric.items():
            for key in keys:
                _positive(sample[stage][key], f"{stage}.{key}")
        for key in ("com_frequency", "barostat_frequency"):
            _positive(sample["wet"][key], f"wet.{key}", integer=True)
        _positive(sample["analysis"]["surface_points"], "analysis.surface_points", integer=True)
        _positive(sample["drying"]["stop_when_solvent_at_most"], "drying.stop_when_solvent_at_most",
                  integer=True, zero=True)
        if sample["wet"]["switch_nm"] >= sample["wet"]["cutoff_nm"]:
            raise ValueError("wet.switch_nm must be smaller than wet.cutoff_nm")
        if 2 * sample["wet"]["cutoff_nm"] >= min(box):
            raise ValueError("Each box length must exceed twice the wet nonbonded cutoff")
        if sample["drying"]["vacuum_box_multiplier_z"] <= 1:
            raise ValueError("drying.vacuum_box_multiplier_z must exceed 1")
        if sample["analysis"]["max_lag_fraction"] > 1:
            raise ValueError("analysis.max_lag_fraction must be at most 1")
        if sample["wet"]["ewald_tolerance"] >= 1 or sample["wet"]["constraint_tolerance"] >= 1:
            raise ValueError("Wet error tolerances must be smaller than 1")
        # Reject non-JSON extensions and nonfinite values before hashing or creating output.
        json.dumps(sample, allow_nan=False)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid or missing sample field: {exc}") from exc
    return sample


def load_sample(path, check_templates=True):
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read sample configuration {path}: {exc}") from exc
    return validate_sample(data, base_dir=path.parent, check_templates=check_templates)


def sample_identity(sample):
    """Bind settings and parameter bytes while ignoring the computer's folder path."""
    payload = {key: value for key, value in sample.items() if key != "_base_dir"}
    template_hashes = []
    for species in sample["species"]:
        for key in ("template_pdb", "template_xml"):
            template_hashes.append([species["name"], key,
                                   hashlib.sha256(template_path(sample, species, key).read_bytes()).hexdigest()])
    content = json.dumps([payload, template_hashes], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def write_json(path, data):
    """Replace metadata atomically, so interruption cannot leave a half-written record."""
    path = Path(path)
    encoded = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Validate a sample without running a simulation")
    parser.add_argument("sample")
    args = parser.parse_args()
    validated = load_sample(args.sample)
    print(json.dumps({"sample_id": validated["sample_id"], "lineage_id": validated["lineage_id"],
                      "sample_identity": sample_identity(validated)}, indent=2))
