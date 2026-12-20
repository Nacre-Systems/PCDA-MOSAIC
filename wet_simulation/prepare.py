"""Assemble validated molecular templates around a supplied rigidly packed structure.

This module assigns no new chemistry: atom order and parameters come from the
declared one-residue templates. Packmol (or equivalent packing) is an external
prerequisite; a successful optimizer exit alone is not a geometry validation.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import openmm as mm
from openmm import app, unit
from scipy.spatial import cKDTree

from workflow_config import load_sample, sample_identity, template_path, write_json


SUPPORTED = {"NonbondedForce", "HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce"}
CORE_FILES = {"system.xml", "structure.cif", "positions.npy", "sample.json"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _read_templates(sample):
    templates = []
    for species in sample["species"]:
        pdb = app.PDBFile(str(template_path(sample, species, "template_pdb")))
        system = mm.XmlSerializer.deserialize(template_path(sample, species, "template_xml").read_text())
        atoms = list(pdb.topology.atoms())
        residues = list(pdb.topology.residues())
        if len(residues) != 1 or residues[0].name != species["name"]:
            raise ValueError(f"{species['name']}: template must contain one matching molecular residue")
        if not atoms or len(atoms) != system.getNumParticles():
            raise ValueError("template particle/topology count mismatch")
        if len({a.name for a in atoms}) != len(atoms) or any(a.element is None for a in atoms):
            raise ValueError("template atoms require unique names and elements")
        xyz = np.asarray(pdb.positions.value_in_unit(unit.nanometer))
        if not np.isfinite(xyz).all():
            raise ValueError("template positions must be finite")
        if any(system.isVirtualSite(i) for i in range(len(atoms))):
            raise ValueError("unsupported virtual sites")
        for i in range(len(atoms)):
            _positive(system.getParticleMass(i).value_in_unit(unit.dalton), "particle mass")
        kinds = [type(f).__name__ for f in system.getForces()]
        if any(kind not in SUPPORTED for kind in kinds):
            raise ValueError(f"unsupported force: {set(kinds) - SUPPORTED}")
        if len(kinds) != len(set(kinds)) or kinds.count("NonbondedForce") != 1:
            raise ValueError("templates require exactly one NonbondedForce and no duplicate force types")
        nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        if nb.getNumParticles() != len(atoms):
            raise ValueError("nonbonded particle count mismatch")
        if nb.getNumGlobalParameters() or nb.getNumParticleParameterOffsets() or nb.getNumExceptionParameterOffsets():
            raise ValueError("unsupported nonbonded global parameters or offsets")
        charge = sum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(len(atoms)))
        if not math.isfinite(charge) or abs(charge) > 1e-6:
            raise ValueError(f"non-neutral molecular template: {species['name']}")
        for i in range(nb.getNumParticles()):
            _, sigma, epsilon = nb.getParticleParameters(i)
            if sigma.value_in_unit(unit.nanometer) < 0 or epsilon.value_in_unit(unit.kilojoule_per_mole) < 0:
                raise ValueError("negative nonbonded particle parameter")
        for i in range(nb.getNumExceptions()):
            a, b, _, sigma, epsilon = nb.getExceptionParameters(i)
            if a == b or sigma.value_in_unit(unit.nanometer) < 0 or epsilon.value_in_unit(unit.kilojoule_per_mole) < 0:
                raise ValueError("invalid nonbonded exception parameter")
        for i in range(system.getNumConstraints()):
            a, b, distance = system.getConstraintParameters(i)
            if a == b:
                raise ValueError("constraint cannot connect a particle to itself")
            _positive(distance.value_in_unit(unit.nanometer), "constraint distance")
        # Reject hidden serializer extensions rather than silently discarding terms.
        tree = ET.fromstring(mm.XmlSerializer.serialize(system))
        allowed_groups = {"NonbondedForce": {"GlobalParameters", "ParticleOffsets", "ExceptionOffsets", "Particles", "Exceptions"},
                          "HarmonicBondForce": {"Bonds"}, "HarmonicAngleForce": {"Angles"},
                          "PeriodicTorsionForce": {"Torsions"}}
        for force in tree.find("Forces"):
            if {child.tag for child in force} != allowed_groups[force.get("type")]:
                raise ValueError("unsupported force serialization terms")
        for section in (tree.find("Constraints"), tree.find("Forces")):
            for term in section.iter():
                for name, value in term.attrib.items():
                    if name in ("p1", "p2", "p3", "p4") and not 0 <= int(value) < len(atoms):
                        raise ValueError("template force/constraint index out of range")
                    if name not in ("type", "name"):
                        try:
                            number = float(value)
                        except ValueError as exc:
                            raise ValueError(f"unsupported nonnumeric force setting: {name}") from exc
                        if not math.isfinite(number):
                            raise ValueError("template force parameters must be finite")
        templates.append((species, pdb, tree))
    return templates


def _molecules_and_topology(sample, templates):
    top = app.Topology()
    chain = top.addChain()
    molecules = []
    for species, pdb, _ in templates:
        atoms = list(pdb.topology.atoms())
        for _ in range(species["count"]):
            residue = top.addResidue(species["name"], chain)
            start = top.getNumAtoms()
            new_atoms = [top.addAtom(a.name, a.element, residue) for a in atoms]
            for a, b in pdb.topology.bonds():
                top.addBond(new_atoms[a.index], new_atoms[b.index])
            molecules.append({"molecule_id": len(molecules), "species": species["name"],
                              "role": species["role"], "atom_start": start, "atom_count": len(atoms)})
    top.setPeriodicBoxVectors(np.diag(sample["box_nm"]) * unit.nanometer)
    return molecules, top


def _validate_topology(actual, expected):
    def identities(top):
        return [(r.name, [(a.name, a.element.symbol if a.element else None) for a in r.atoms()]) for r in top.residues()]
    if identities(actual) != identities(expected):
        raise ValueError("packed molecule identity, atom order, or count mismatch")
    expected_bonds = {tuple(sorted((a.index, b.index))) for a, b in expected.bonds()}
    if any(tuple(sorted((a.index, b.index))) not in expected_bonds for a, b in actual.bonds()):
        raise ValueError("packed topology contains a bond absent from the molecular templates")


def assemble(sample, templates=None):
    """Copy all supported force terms, shifting only particle indices."""
    templates = _read_templates(sample) if templates is None else templates
    wet = sample["wet"]
    if min(sample["box_nm"]) <= 2 * wet["cutoff_nm"]:
        raise ValueError("box edges must exceed twice the wet nonbonded cutoff")
    if not 0 < wet["switch_nm"] < wet["cutoff_nm"]:
        raise ValueError("switch_nm must lie between zero and cutoff_nm")
    dispersion = wet.get("dispersion_correction", True)
    if type(dispersion) is not bool:
        raise ValueError("dispersion_correction must be boolean")
    root = ET.fromstring(mm.XmlSerializer.serialize(mm.System()))
    aggregate = {}
    offset = 0
    for species, pdb, template in templates:
        for force in template.find("Forces"):
            kind = force.get("type")
            if kind not in aggregate:
                aggregate[kind] = copy.deepcopy(force)
                for group in aggregate[kind]:
                    group.clear()
                root.find("Forces").append(aggregate[kind])
            elif {k: v for k, v in force.attrib.items() if k != "name"} != {
                    k: v for k, v in aggregate[kind].attrib.items() if k != "name"}:
                raise ValueError(f"incompatible {kind} settings across templates")
        for _ in range(species["count"]):
            for particle in template.find("Particles"):
                root.find("Particles").append(copy.deepcopy(particle))
            for constraint in template.find("Constraints"):
                term = copy.deepcopy(constraint)
                for key in ("p1", "p2"):
                    term.set(key, str(int(term.get(key)) + offset))
                root.find("Constraints").append(term)
            for force in template.find("Forces"):
                for group in force:
                    for original in group:
                        term = copy.deepcopy(original)
                        for key in ("p1", "p2", "p3", "p4"):
                            if key in term.attrib:
                                term.set(key, str(int(term.get(key)) + offset))
                        aggregate[force.get("type")].find(group.tag).append(term)
            offset += pdb.topology.getNumAtoms()
    system = mm.XmlSerializer.deserialize(ET.tostring(root, encoding="unicode"))
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    # These are declared condensed-phase settings; molecular charges/LJ terms remain unchanged.
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(wet["cutoff_nm"] * unit.nanometer)
    nb.setUseSwitchingFunction(True)
    nb.setSwitchingDistance(wet["switch_nm"] * unit.nanometer)
    nb.setEwaldErrorTolerance(wet["ewald_tolerance"])
    nb.setUseDispersionCorrection(dispersion)
    charge = sum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(offset))
    if abs(charge) > 1e-6:
        raise ValueError(f"non-neutral periodic system: {charge} elementary charges")
    system.addForce(mm.CMMotionRemover(wet["com_frequency"]))
    system.setDefaultPeriodicBoxVectors(*(np.diag(sample["box_nm"]) * unit.nanometer))
    molecules, top = _molecules_and_topology(sample, templates)
    return system, top, molecules


def _validate_packing(sample, templates, top, xyz, molecules):
    tolerance = _positive(sample["wet"].get("packing_geometry_tolerance_nm", .0003), "packing_geometry_tolerance_nm")
    clearance = _positive(sample["wet"].get("packing_min_distance_nm", .199), "packing_min_distance_nm")
    if xyz.shape != (top.getNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise ValueError("packed positions must be finite and match the atom count")
    templates_by_name = {s["name"]: np.asarray(p.positions.value_in_unit(unit.nanometer)) for s, p, _ in templates}
    owners = np.empty(len(xyz), dtype=int)
    for molecule in molecules:
        start, count = molecule["atom_start"], molecule["atom_count"]
        owners[start:start + count] = molecule["molecule_id"]
        reference = templates_by_name[molecule["species"]]
        reference = reference - reference.mean(axis=0)
        observed = xyz[start:start + count] - xyz[start:start + count].mean(axis=0)
        u, _, vt = np.linalg.svd(reference.T @ observed)
        # A proper rotation preserves stereochemistry; distance-only checks admit mirror images.
        rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
        if np.max(np.linalg.norm(reference @ rotation - observed, axis=1)) > tolerance:
            raise ValueError("packing altered internal molecular geometry (or wrapped a molecule)")
    box = np.asarray(sample["box_nm"])
    pairs = cKDTree(xyz % box, boxsize=box).query_pairs(clearance, output_type="ndarray")
    if len(pairs) and np.any(owners[pairs[:, 0]] != owners[pairs[:, 1]]):
        raise ValueError("periodic intermolecular clash in packed structure")
    return {"minimum_intermolecular_distance_nm": clearance, "rigid_geometry_tolerance_nm": tolerance,
            "checks": ["residue_and_atom_identity", "proper_rigid_transform", "periodic_intermolecular_clearance"]}


def write_bundle(folder, sample, system, top, xyz, molecules, metadata):
    """Write into a directory owned by the caller after its exclusive creation."""
    folder = Path(folder)
    copied = {k: copy.deepcopy(v) for k, v in sample.items() if k != "_base_dir"}
    (folder / "templates").mkdir()
    for i, species in enumerate(sample["species"]):
        for key, suffix in (("template_pdb", "pdb"), ("template_xml", "xml")):
            relative = f"templates/{i:03d}.{suffix}"
            shutil.copyfile(template_path(sample, species, key), folder / relative)
            copied["species"][i][key] = relative
    write_json(folder / "sample.json", copied)
    (folder / "system.xml").write_text(mm.XmlSerializer.serialize(system))
    np.save(folder / "positions.npy", xyz, allow_pickle=False)
    with (folder / "structure.cif").open("w") as handle:
        app.PDBxFile.writeFile(top, xyz * unit.nanometer, handle)
    copied = load_sample(folder / "sample.json")
    manifest = {"schema_version": 1, "sample_id": sample["sample_id"], "lineage_id": sample["lineage_id"],
                "sample_identity": sample_identity(copied), "source_sample_identity": sample_identity(sample),
                "engine_version": mm.__version__, "box_nm": list(sample["box_nm"]),
                "molecule_ids": [m["molecule_id"] for m in molecules], "molecules": molecules, **metadata}
    manifest["hashes"] = {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    write_json(folder / "manifest.json", manifest)
    return manifest


def prepare(sample_path, packed_structure, output_dir):
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    sample = load_sample(sample_path)
    templates = _read_templates(sample)
    system, top, molecules = assemble(sample, templates)
    packed_path = Path(packed_structure)
    if packed_path.suffix.lower() not in (".pdb", ".cif", ".mmcif"):
        raise ValueError("packed structure must be a residue-labelled PDB or mmCIF file")
    packed = app.PDBFile(str(packed_path)) if packed_path.suffix.lower() == ".pdb" else app.PDBxFile(str(packed_path))
    packed_box = packed.topology.getPeriodicBoxVectors()
    if packed_box is not None and not np.allclose(packed_box.value_in_unit(unit.nanometer),
                                                np.diag(sample["box_nm"]), atol=1e-4, rtol=0):
        raise ValueError("packed box differs from the configured orthorhombic box")
    _validate_topology(packed.topology, top)
    xyz = np.asarray(packed.positions.value_in_unit(unit.nanometer))
    validation = _validate_packing(sample, templates, top, xyz, molecules)
    output.mkdir(parents=True, exist_ok=False)
    return write_bundle(output, sample, system, top, xyz, molecules,
                        {"stage": "wet_prepared", "packed_source_sha256": digest(packed_path),
                         "packing_validation": validation})


def load_prepared(folder):
    """Verify a complete immutable bundle before deserializing scientific inputs."""
    folder = Path(folder).resolve()
    manifest = json.loads((folder / "manifest.json").read_text())
    hashes = manifest.get("hashes", {})
    if manifest.get("schema_version") != 1 or manifest.get("stage") not in ("wet_prepared", "wet_endpoint"):
        raise ValueError("unsupported or incomplete wet bundle")
    if not isinstance(hashes, dict) or not CORE_FILES.issubset(hashes):
        raise ValueError("incomplete prepared input hashes")
    for name, expected in hashes.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"prepared input hash mismatch: {name}")
    sample = load_sample(folder / "sample.json")
    for species in sample["species"]:
        for key in ("template_pdb", "template_xml"):
            path = template_path(sample, species, key).resolve()
            if not path.is_relative_to(folder) or str(path.relative_to(folder)) not in hashes:
                raise ValueError("prepared template missing from local hashes")
    if sample_identity(sample) != manifest.get("sample_identity"):
        raise ValueError("prepared sample identity mismatch")
    if (sample["sample_id"], sample["lineage_id"]) != (manifest.get("sample_id"), manifest.get("lineage_id")):
        raise ValueError("prepared sample or lineage identity mismatch")
    system = mm.XmlSerializer.deserialize((folder / "system.xml").read_text())
    pdb = app.PDBxFile(str(folder / "structure.cif"))
    xyz = np.load(folder / "positions.npy", allow_pickle=False)
    if xyz.shape != (system.getNumParticles(), 3) or not np.isfinite(xyz).all():
        raise ValueError("prepared position count or finiteness mismatch")
    expected_molecules, expected_top = _molecules_and_topology(sample, _read_templates(sample))
    _validate_topology(pdb.topology, expected_top)
    if manifest.get("molecules") != expected_molecules or manifest.get("molecule_ids") != list(range(len(expected_molecules))):
        raise ValueError("prepared molecule identity mismatch")
    box = np.diag(sample["box_nm"])
    system_box = [v.value_in_unit(unit.nanometer) for v in system.getDefaultPeriodicBoxVectors()]
    if not np.allclose(system_box, box, atol=1e-8, rtol=0):
        raise ValueError("prepared system box differs from sample")
    if not np.allclose(pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer), box, atol=1e-4, rtol=0):
        raise ValueError("prepared topology box differs from sample")
    if not np.allclose(pdb.positions.value_in_unit(unit.nanometer), xyz, atol=1e-4, rtol=0):
        raise ValueError("prepared structure and positions differ")
    # Use template connectivity: coordinate formats may omit custom-residue bonds.
    return sample, system, expected_top, xyz, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("packed_structure", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = prepare(args.sample, args.packed_structure, args.output)
    print(json.dumps({"stage": result["stage"], "molecules": len(result["molecules"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
