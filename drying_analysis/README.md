# Drying analysis

This module shares explicit molecule selections and structural descriptors with wet analysis. It adds sampled head-contact memory, laboratory-frame axis P2 memory, optional head-exposure patterns, and descriptive first-sampled 1/e crossing bounds. It does not fit kinetic or thermodynamic models or establish solvent-memory causality.

Run from the publication folder after a bounded drying run:

```sh
python -m wet_analysis.export --sample WORK/film/sample.json \
  --structure WORK/film/structure.cif \
  --frames WORK/dry/segment-*/coordinates.npz \
  --output WORK/dry-analysis-input --periodic-axes 0 1
python -m drying_analysis --sample WORK/film/sample.json \
  --coordinates WORK/dry-analysis-input/coordinates.npz \
  --topology WORK/dry-analysis-input/topology.json \
  --output WORK/dry-analysis.json
```

The shared exporter is documented in `wet_analysis/README.md`. Outputs must not exist. With no explicit atomic radii, contacts and orientations run and `exposure_status` records that exposure was not computed. To compute exposure, pass exporter `--radii radii.json`, containing an element-to-radius mapping in nm, or put that mapping in `analysis.radii_nm_by_element` in the original configuration before preparing/running the sample. The mapping must cover every solute atom. Radii are a modeling choice, not inferred from Lennard-Jones parameters or element defaults.

`head_surface` implements finite-point Shrake–Rupley area with the configured probe radius and point count. The denominator retains occlusion by the same complete molecule. The numerator includes all solute atoms. Solvent occlusion is deliberately excluded by the bundle contract, so this is a solute-only exposure descriptor. A zero reference area fails visibly. Periodic spheres too large for the nearest-image calculation are rejected. Surface-point and probe-radius sensitivity must be checked for a scientific interpretation.

`memory_curves(times, lineage_ids, contacts, axes, exposure=None, max_lag_fraction=.5)` requires fixed molecule identity, unit axes and a stable contact column for every unique unordered molecule pair. The CLI records `molecule_ids` and `pair_order`. Contact memory uses head-pair contacts and divides by all occupied initial contact observations; intermittent memory permits rebinding, while sampled-continuous memory requires contact at every saved frame between origin and endpoint. It does not rule out contact breaks between saved frames. Orientation is the mean P2 of each molecule's endpoint-axis dot product; exposure memory is a molecule-identity Pearson pattern correlation and is undefined for a constant pattern.

Time grids must be regular within and across the included contiguous lineage segments. Lag pairs never cross a segment boundary, and a lineage label cannot reappear after another segment. Irregular grids preserve per-frame descriptors but produce an explicit unavailable-memory status; the code does not invent a regular grid. The maximum lag derives from the longest available contiguous segment and the supplied fraction. Origin counts and contact observations are reported at every lag. This first pass does not impose a universal minimum-origin sufficiency rule.

`first_crossing` reports `below_resolution`, `bracketed`, `right_censored` or `insufficient`. A first-positive-lag crossing supplies only a zero-to-first-lag bound. An interior bracket may include a linear-interpolation estimate with both bounds; this is not an exact relaxation time. An absent crossing supplies only the last sampled lower bound. Missing lag values make the result insufficient rather than bridging gaps. Later sampled rebounds are flagged. Bounds describe the sampled curve, not unobserved behavior between lags.

The surface/contact descriptors generalize preserved source 055. Memory and crossing logic generalize a bounded subset of 060; sources 056–059 and 061–064 remain historical import/audit/diagnostic context. No active code imports historical snapshots. This pass omits common-rotation removal, permutation bias diagnostics, solvent-loss clocks, loading-regime selection, cutoff/probe sensitivity reports, historical trajectory reconstruction and figures. Those omissions are not evidence that the corresponding historical analyses are unnecessary or reproduced here.
