# Shared configuration contract

The sample/bundle interface below remains in use. Staged wet protocols and drying continuation now add separately bound protocol/control records; see the simulation module READMEs and `configuration-guide.md` for those executable interfaces.

Use plain Python dicts; avoid new frameworks. `workflow_config.py` provides:
- `load_sample(path, check_templates=True) -> dict`: parse/validate JSON; attaches `_base_dir` for template resolution.
- `validate_sample(data, base_dir=None, check_templates=True) -> dict`: validate a copy, preserving JSON values plus `_base_dir`.
- `template_path(sample, species, key) -> pathlib.Path`: resolve `template_pdb`/`template_xml` relative to the sample JSON directory.
- `sample_identity(sample) -> str`: SHA-256 over canonical config (excluding `_base_dir`) and declared template content hashes.
- `write_json(path, data)`: atomic JSON write; serialization rejects NaN.

Sample fields:
```
{
  "schema_version": 1,
  "sample_id": "sample-001",
  "lineage_id": "sample-001-wet",
  "box_nm": [5.0, 5.0, 5.0],
  "species": [
    {"name":"SOL","role":"solute","count":2,
     "template_pdb":"templates/SOL.pdb","template_xml":"templates/SOL.xml",
     "selections":{"head":["H1","H2"],"axis":["A1","A2"]}},
    {"name":"SV1","role":"solvent","count":4,
     "template_pdb":"templates/SV1.pdb","template_xml":"templates/SV1.xml",
     "selections":{}}
  ],
  "seeds":{"packing":1,"velocities":2,"thermostat":3,"barostat":4},
  "wet":{"temperature_K":298.15,"pressure_bar":1.0,"friction_per_ps":1.0,
         "dt_ps":0.002,"cutoff_nm":1.0,"switch_nm":0.9,"ewald_tolerance":0.0005,
         "constraint_tolerance":0.000001,"com_frequency":100,"barostat_frequency":25},
  "drying":{"temperature_K":298.15,"friction_per_ps":1.0,"dt_ps":0.001,
            "vapor_gap_nm":4.0,"vacuum_box_multiplier_z":4.0,
            "collection_interval_ps":5.0,"save_interval_ps":50.0,
            "stop_when_solvent_at_most":0,"duration_ps":5100.0},
  "analysis":{"contact_cutoff_nm":0.45,"head_contact_cutoff_nm":0.45,
              "probe_nm":0.14,"surface_points":960,"max_lag_fraction":0.5}
}
```

At least one positive-count solute; positive integer total molecule count; unique species/residue names; counts nonnegative integers (not bool). All species have explicit role solute/solvent and templates even if count zero. Selections may be empty for simulation-only inputs; analysis requiring head or axis checks those selections at the call boundary. One molecular residue per template. Use supplied topology identities, never fixed atom counts. Orthorhombic boxes only in this first version. Wet/drying sections contain explicit positive finite scalar settings; unknown stage-specific extensions are owned and validated by the component. No field silently changes historical protocol semantics.

The repository includes full PCDA examples plus a tiny neutral synthetic software-test configuration. Active components import only this shared helper and active package modules, never the separately preserved source archive or original paths. Prepared inputs use `system.xml`, `structure.cif`, `positions.npy`, `sample.json`, `manifest.json` with hashes. Fresh output APIs reject existing destinations; explicit native resume verifies and continues its existing run. Checkpoints record exact sample/config hash, engine version and platform; portable state use creates a new lineage, never a silent native resume.

Test runtime: Python 3.12.14, OpenMM 8.6, NumPy 2.5.2 and SciPy 1.18.0. Historical OpenMM 8.5.2 is kept as provenance; no production-equivalence claim follows from software tests on 8.6.
