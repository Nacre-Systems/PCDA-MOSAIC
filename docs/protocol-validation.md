# Full protocol port: validation and remaining limits

Verified locally on 2026-11-02 using Python 3.12.14, OpenMM 8.6, NumPy 2.5.2 and SciPy 1.18.0. The original production environment used OpenMM 8.5.2. No full-size campaign, GPU job or cloud operation was run.

## Implemented

The executable reference presets reproduce the 200 ps staged wet pilot and the subsequent 6 ns restraint release plus 300 ns free sampling. Configured atom selections replace the original fixed PCDA selection. The port includes minimization, pilot screens, phase-specific seeds, verified parent positions/velocities, native checkpoint resume, committed output recovery, locks, storage admission and bounded execution. Explicit wet portable branches use a new lineage and new phase seeds.

Drying supports the historical fresh thermal/minimized initialization, numerical pilot and disposable preflight; native resume and bounded continuation; and portable migration with new lineage/seed, state comparison and reference energy/force checks. Complete molecules, original atom IDs, constraints, force parameters and survivor velocities are retained. A portable branch creates a self-contained prepared bundle for its later resume and analysis.

## Evidence

Run from the repository root using the documented environment:

```sh
python -m unittest discover -s tests -v
```

**86 tests passed.** They include the original first-pass checks plus staged execution, partial-stage and stage-boundary resume, phase transfer, native continuation after removal, explicit migration, time/disk/signal handling, locking, corruption rejection and crash recovery. The source-dependent comparisons are local audit tests; they skip when the deliberately excluded `_sources` archive is absent from a source distribution.

Before the initial GitHub upload, the same command ran against a clean export of the 79 selected repository files: **82 passed, 4 source-audit tests skipped, no failures** (86 discovered; 15.215 seconds). This confirms that the exported workflows do not require the local archive. The 110 preserved snapshots and their original files were also rechecked successfully.

| Comparison | Result |
| --- | --- |
| Pilot preset versus actual source-002 stage literal | Exact stage names, durations, timesteps, restraint strengths and barostat frequencies |
| Equilibration preset versus source-003 and source-004 schedule functions | Exact schedule; 6,000 ps release plus 300,000 ps free sampling |
| Wet assembly versus actual source-002 function | Identical serialized OpenMM Systems for all five reference compositions at reduced counts |
| Projection versus source 042, full and whole-molecule-deleted fixtures | Identical System XML and zero Reference energy/force differences |
| Slab construction versus source 041 | Zero Reference energy/force differences on the same small fixtures; descriptive Force name differs |
| Whole-molecule opening versus source geometry | Exact coordinates and box on a bonded boundary-crossing fixture |
| Native state/restart | Committed coordinates, velocities, box, time, settings and identities checked; repeated resumes of the same checkpoint agree; uninterrupted NVT and fixed-box drying checks pass |
| Portable migration | Explicit new identity and seed, original energy/force tolerances, disposable probe, and subsequent native resume tested |
| Relocation and integration | Independent temporary copy runs shortened pilot/resume → equilibration/resume → drying/resume → native extension → portable branch → analysis |

The independent audit and exact source locations are in [protocol-parity-audit.md](protocol-parity-audit.md). The reviewer identified and then verified repairs for completed-output preservation, missing-tail detection, storage admission before dynamics, constraint projection, initial-commit recovery and analysis provenance. Analysis now binds frames to the complete run identity, including external wet protocol settings and bounded-run minimization options.

The record of committed progress rejects a history truncated behind that record, while allowing a valid commit that precedes an interrupted progress-record write. Failed admission does not overwrite a valid completed result. Uncommitted partial directories remain separate from restart parents.

On the original workstation, `python provenance/verify_sources.py --originals` verified that all **110 snapshots and original source files** matched their recorded SHA-256 hashes. No original source was edited. That inventory and the unchanged snapshots are local preservation records, deliberately excluded from this repository.

## Deliberate differences and scope limits

- Sample identities, counts, roles, selections, phase seeds and physical settings are explicit. Matching a method does not mean the example seeds reproduce a historical trajectory or that parameters transfer to arbitrary chemistry.
- Wet pilot checkpoint cadence is expressed by explicit intervals and stage boundaries. The old global-step modulo produced an offset cadence after the timestep change. Output commits are immutable and verified instead of truncating/reusing a mutable pilot trajectory.
- Drying accepts any explicitly recorded tighter stopping threshold; the historical code allowed the specific 99 → 9 amendment. Physical protocol edits remain rejected.
- Portable branches are explicitly labeled and never used as fallback for failed native checkpoints. Historical campaign directory/checkpoint formats are not automatically imported. The slab Force name difference prevents treating physical equality as an identical original System hash.
- Native NPT checkpoints restore the committed state. Bitwise identity with an uninterrupted stochastic NPT trajectory is not promised. Long trajectories, GPU execution, historical OpenMM 8.5.2 checkpoint compatibility and cross-engine equivalence still need validation in the matching environment.
- CUDA option defaults now match the historical precision/settings and are recorded, but local option-dispatch checks are not GPU execution evidence.
- Full historical trajectory-result regression, new-chemistry parameter assignment, physical evaporation/convergence validation, upstream packing automation and extended analyses remain separate release work.

These limits do not leave the requested protocol execution/restart port deferred; they define what the local checks establish before a production or public reproducibility claim.
