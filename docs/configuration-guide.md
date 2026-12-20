# Changing the sample without changing the methods

Start from an example JSON and give the sample and its new simulation branch distinct, traceable identifiers. `sample_id` identifies the material/composition/replicate; `lineage_id` identifies one continuous branch. Do not reuse a lineage for a portable-state restart or a different protocol.

| Input | Meaning |
| --- | --- |
| `species[].name` | Residue label matching the corresponding single-molecule template |
| `species[].role` | `solute` is retained; `solvent` may be collected as a whole molecule during drying |
| `species[].count` | Explicit integer composition, independent of solvent name |
| `template_pdb`, `template_xml` | Relative local paths to molecular geometry and matching OpenMM parameters |
| `selections.contact` | Atom names used for the intermolecular contact graph; name heavy atoms explicitly if that is the intended measurement |
| `selections.head` | Atom names defining the chemical group of interest |
| `selections.axis` | Two atom names defining a molecular orientation |
| `box_nm` | Three orthorhombic lengths, not a concentration inferred from a solvent name |
| `seeds` | Explicit reproducibility inputs; zero is rejected because it asks OpenMM to choose a seed |
| `wet` | Temperature, pressure, integrator, nonbonded and constraint settings |
| `drying` | Film geometry, collection/save intervals, requested duration and remaining-solvent stop count |
| `analysis` | Contact thresholds, exposure probe/resolution and maximum lag fraction |

Do not replace atom counts in the code when using another sample. Counts come from topology and the declared molecular instances. A solvent mixture is a list of solvent species; every removable molecule must satisfy the same geometric collection rule and charge restrictions.

The first preparation pass supports neutral, fixed-topology molecules and orthorhombic cells. It does not imply support for arbitrary force classes, ions, reactive systems, virtual sites or all molecular geometries. The simulation modules reject unsupported parameter representations rather than dropping terms. Analysis requires whole-molecule coordinates and explicit identities; arbitrary periodic image reconstruction from only two axis atoms is not a substitute for bonded unwrapping.

All time fields use ps, lengths use nm, temperature uses K and pressure uses bar. The drying interval settings must correspond to exact integer time steps. The collection planes lie outside the initial film; a solvent molecule is removed only when every atom is beyond a plane. The protective solute and periodic-boundary margins stop an invalid geometry instead of continuing silently.

Templates and settings are included in the input identity hash. Moving the entire folder preserves identity; changing parameters or selections changes it. Hash checking establishes file identity, not scientific correctness. Preserve template provenance and verify the intended force field before using a new chemistry.

Staged wet execution takes a separate protocol JSON containing phase seeds, explicit restraint selections, ordered stages, sampling/checkpoint intervals, minimization, pilot-screen settings and parent-admission requirements. The full protocol is included in restart identity and in the fingerprint attached to analysis frames. Use `wet_simulation.protocol`, with the executable examples under `examples/*/protocols`; the older bounded segment runner does not infer a staged protocol.

Drying reference examples explicitly select thermal velocities, minimization, a numerical pilot and a disposable preflight. Keeping supplied wet velocities is a separate supported initialization option. `minimum_free_gib`, `runtime_free_gib` and `runtime_limit_hours` specify operational bounds in the reference settings. Extension duration and a tighter solvent target are recorded by the continuation command without editing physical sample settings. Native resume preserves lineage; portable migration requires a new lineage and seed and emits a new prepared bundle for analysis and future resume.
