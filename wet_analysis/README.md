# Wet analysis

This is a reusable first pass over saved coordinates. It reports unique intermolecular contacts, connected-component sizes, monomer fractions, explicit head contacts, local axis P2, global axis order, and optional block-permutation diagnostics. It does not establish equilibrium or reproduce all historical reports.

Run from the publication folder, with the same Python environment used for simulation:

```sh
python -m wet_analysis.export --sample WORK/wet/sample.json \
  --structure WORK/wet/structure.cif \
  --frames WORK/wet/snapshots/step-*/coordinates.npz \
  --output WORK/wet-analysis-input --periodic-axes 0 1 2
python -m wet_analysis --sample WORK/wet/sample.json \
  --coordinates WORK/wet-analysis-input/coordinates.npz \
  --topology WORK/wet-analysis-input/topology.json \
  --output WORK/wet-analysis.json
```

`WORK/wet` is a completed bounded wet-run bundle, or use the original prepared structure/sample with snapshots belonging to that prepared bundle. Outputs must not exist. The exporter reads frame files in supplied order; it never sorts, interpolates or drops frames. A final short report interval remains usable for structural descriptors but makes a regular-lag diagnostic unavailable.

Add `--block-size N --permutations 999 --seed 0` to request a two-group intact-block permutation diagnostic. Each lineage needs an even number of at least four blocks, and `N` must divide its frame count. The mean, variance and empirical-CDF p-values are unadjusted exploratory diagnostics. Choosing a block size that represents temporal dependence and any multiplicity correction remains the analyst's responsibility. The ACF is the historical normalized biased estimator; all values are null for a constant series. No ACF crosses a lineage boundary.

## Saved-frame bridge

`export_bundle(sample, structure, frames, output, periodic_axes=(0,1,2), radii_by_element=None)` in `wet_analysis.export` accepts:

- An original complete `structure.cif`, with species and atom order matching configured PDB templates.
- Each frame's `coordinates.npz`: `positions_nm[atoms,3]`, `box_vectors_nm[3,3]`, scalar `time_ps`, and optionally integer `source_atom_indices[atoms]`. Without an atom map, full original atom order is assumed.
- Sibling `metadata.json`: `sample_id`, `lineage_id`, `sample_identity` (or `identity.sample_identity`) and `hashes["coordinates.npz"]`. The recorded coordinate hash is verified. `time_ps` and `solvent_remaining` are also checked when supplied.

For generated bundles, the sibling structure `manifest.json` must match the supplied sample identity and structure hash. Frame `input_manifest_sha256` must match the original source manifest; a wet endpoint's explicit `input_sample_identity` and `input_manifest_sha256` account for changed NPT box dimensions. Other ancestors are not implicitly accepted. One export contains one verified configured lineage; combine branches only with independently verified provenance and the explicit lower-level array contract.

Complete solute molecules must remain present in every frame, and any retained solvent must be whole. The exporter derives stable molecule IDs from original residue indices, reconstructs molecules using the template bond graph, and counts remaining solvent molecules from retained atom identities. Disconnected template graphs, inconsistent periodic cycles and bond displacements too large for its nearest-image contract fail visibly. The output excludes solvent coordinates; it retains their counts.

## Explicit array contract

A direct analysis bundle has:

- NPZ `positions_nm[frames,solute_atoms,3]`, `box_nm[frames,3]`, `time_ps[frames]`, Unicode `lineage_ids[frames]`; optional integer `solvent_count[frames]`.
- JSON `schema_version:1`, `sample_id`, `lineage_id`, `periodic_axes`, `coordinate_convention:"molecules_unwrapped"`, and `molecules:[{id,species,atom_indices,atom_names,radii_nm?}]`.

All atom indices form an exact partition of the coordinate array, with full ordered atom-name lists matching each species' PDB template. Molecule counts must match all configured solutes. Selections `contact`, `head`, and two-endpoint `axis` are explicit atom names in each solute's sample configuration. Contact groups can contain different numbers of atoms per species. Supplied `sample_identity` is checked when present. Direct bundles are an interchange boundary: the caller is responsible for the declared bonded-unwrapped coordinates and source provenance; use the exporter for generated simulation output.

Contacts include atom distances at or below the supplied cutoff and count each unordered molecule pair once, excluding self pairs. Fractions use the actual molecule count; possible-pair normalization is undefined for one molecule. Axis endpoints use bonded-unwrapped coordinates, so a long molecular axis is not folded into a shorter box image. Periodicity is applied only to intermolecular distances on declared orthorhombic axes.

## Scope and provenance

The graph method follows preserved sources 018/025; ACF and block diagnostics follow 026, with explicit time-grid validation and constant-series handling. Named head/axis descriptors generalize a bounded subset of 031. All historical source snapshots remain separate; active methods do not import them.

This pass omits DCD/archive readers, historical discovery/status audits, orientational phase-space entropy proxies, direct pair energies, automatic block selection, persistence-statistic permutation tests, Holm correction and published figures. The bridge supports current NPZ snapshots; historical inputs need an explicit verified conversion. Arrays are loaded in memory, so very large campaigns will need a later streaming adapter. No research trajectory or production result was processed as part of the software tests.
