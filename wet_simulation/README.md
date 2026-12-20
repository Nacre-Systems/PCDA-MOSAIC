# Wet preparation and explicit staged equilibration

The reusable wet method assembles supplied molecular templates, runs an explicit
staged stability pilot, and transfers its coordinates, velocities and elapsed
time into a separately seeded equilibration phase. All species, molecular
counts, restraint atom names, stage durations and phase seeds are inputs.
Completing the protocol does not establish equilibration, convergence or force
field validity.

The executable PCDA examples reproduce the original **200 ps pilot**, followed
by **6 ns of restrained release and 300 ns of free NPT sampling**. The short
synthetic examples exercise the same stage transitions without claiming physical
validity. Originals remain unchanged in a separate local source archive. See
[`../docs/protocol-parity-audit.md`](../docs/protocol-parity-audit.md) for the
source-derived method comparison.

## Run the small example

From the repository root, using the documented environment:

```sh
python -m wet_simulation.prepare examples/synthetic/sample.json examples/synthetic/packed.cif /tmp/wet-prepared
python -m wet_simulation.protocol /tmp/wet-prepared /tmp/wet-pilot --protocol examples/synthetic/protocols/pilot.json --platform Reference --check-only
python -m wet_simulation.protocol /tmp/wet-prepared /tmp/wet-pilot --protocol examples/synthetic/protocols/pilot.json --platform Reference
python -m wet_simulation.protocol /tmp/wet-pilot /tmp/wet-equilibrated --protocol examples/synthetic/protocols/equilibration.json --platform Reference
```

A fresh run rejects an existing output. A preflight checks inputs, configuration,
platform, available storage and finite initial state without creating a new
output or advancing dynamics. It does not perform minimization or the final
checkpoint probe. No cloud resource, remote execution or production-duration run
is launched by these examples unless the user runs the production protocol.

CUDA uses the historical `Precision=mixed` and `DeviceIndex=0` defaults; explicit
`--platform-properties` JSON can override them and the actual values are bound
to native restart identity. CPU uses the requested `--threads` count. These
options were checked locally, but CUDA execution was not available for validation.

## Explicit protocol contract

`run_protocol(input_bundle, output_dir, protocol, *, resume=False,
platform='CPU', platform_properties=None, threads=1, max_wall_seconds=300.,
stop_after_steps=None, check_only=False, branch_lineage_id=None,
min_free_bytes=1073741824)` accepts a JSON file path or a dictionary. Unknown
configuration fields fail, so misspelled scientific settings are not ignored.

| JSON field | Required meaning |
| --- | --- |
| `schema_version` | `1` |
| `kind` | `pilot` or `equilibration` |
| `seeds` | Explicit positive 32-bit `velocities`, `thermostat`, `barostat` seeds |
| `restraints` | Map each selected species to its explicit atom-name list; every selected species must be present with positive count |
| `stages` | Ordered unique names with `duration_ps`, `dt_ps`, `restraint_k` in kJ mol⁻¹ nm⁻², and integer `barostat_frequency` (`0` disables pressure moves) |
| `check_interval_ps` | Temperature, energy and density sampling interval within each stage |
| `coordinate_interval_ps` | DCD/snapshot cadence within each stage |
| `checkpoint_interval_ps` | Maximum committed segment duration; stage boundaries and pauses also commit |
| Pilot `minimization` | Explicit `tolerance_kj_mol_nm` and positive `max_iterations` |
| Pilot `screen` | Unrestrained `stage` name, `temperature_tolerance_K`, `density_relative_tolerance`, and `min_samples` ≥ 2 |
| Equilibration `parent_admission` | Required parent `duration_ps` and Boolean `require_pilot_screen` |

Every duration and interval must be an integer multiple of every applicable
stage timestep. Temperature, pressure, friction, constraint tolerance and
molecular force settings come from the prepared sample. No generic module
contains PCDA or solvent residue names or campaign molecule counts.

The pilot uses packed coordinates as restraint anchors, minimizes, records the
maximum resulting force, initializes velocities with the explicit velocity seed,
and applies velocity constraints. Equilibration requires a completed parent with
a successful final checkpoint probe and the configured pilot admission screen;
it anchors restraints at the parent's final coordinates and preserves parent
velocities without minimization or velocity randomization. The velocity seed is
recorded for each phase but is only used when pilot velocities are initialized.

The original pilot screen compares mean free-stage temperature with the target
and compares mean density in the first and second halves. PCDA example limits
are 2 K and 1%; a failure is `REVIEW_REQUIRED` and blocks a phase configured to
require `PASS`. Short synthetic thresholds are deliberately relaxed software
checks. A passed pilot screen does not validate equilibrium.

## Native continuation and durable output

```sh
python -m wet_simulation.protocol /tmp/wet-prepared /tmp/wet-pilot --protocol examples/synthetic/protocols/pilot.json --platform Reference --stop-after-steps 3
python -m wet_simulation.protocol /tmp/wet-prepared /tmp/wet-pilot --protocol examples/synthetic/protocols/pilot.json --platform Reference --resume
```

Use a previously unused output for the first command. `SIGTERM`, `SIGINT`, the
wall-time bound, an explicit step bound and low remaining storage pause at a
durable checkpoint; the CLI returns `124`. Checks run between integration
chunks and cannot interrupt an engine call or minimization already in progress.
A new run fails storage admission before output creation if the conservative
projection for the complete remaining protocol does not fit. Resumes under low
space retain their last committed state and return paused. The storage estimate
includes checkpoint/state files, DCD and uncompressed snapshot sizes plus the
configurable reserve; available space is checked again before each segment.

An exclusive process lock prevents simultaneous writes. `initial/` and each
`segment-000001/` are committed by a flushed atomic directory rename and remain
immutable. Each segment records its contiguous start/end step, stage, actual
time, settings, energy, trajectory frame count, artifact hashes and a hash of
the previous segment metadata. Durable `progress.json` detects missing final
segments. Uncommitted `.pending-*` directories are preserved for inspection and
ignored on restart. An interruption during initial minimization before the
first commit has no resumable checkpoint and fails explicitly on resume.

Native resume checks all committed artifacts, input/sample/configuration
identity, runtime system and integrator hashes, source-code hashes, OpenMM and
Python versions, host/platform properties, step/time, energy, restraint strength,
and timestep. It compares loaded positions, velocities and box against the
committed portable state. A partially completed stage continues from its offset;
a boundary checkpoint applies the following stage exactly once. No incompatible
checkpoint silently falls back to a portable state.

The native checkpoint restores the committed molecular state. **Bitwise equality
to an uninterrupted NPT trajectory is not guaranteed.** In OpenMM 8.5.2 the
Monte Carlo barostat has internal attempt/adaptation counters that are
initialized when its implementation is constructed; tests observed divergence
after a partial-barostat-interval restart despite identical restored positions,
velocities, box, time and energy. See the upstream
[MonteCarloBarostatImpl source](https://github.com/openmm/openmm/blob/8.5.2/openmmapi/src/MonteCarloBarostatImpl.cpp).
This also limits the original scripts; the port does not alter the pressure
algorithm to manufacture an equivalence claim. Tests verify exact state
restoration, equal continuations from copies of the same checkpoint on Reference,
and uninterrupted/resumed NVT equality.

One operational change is deliberate: checkpoints use the explicit interval
within each stage, and pauses create additional immutable segments. The original
pilot used a global-step modulo that shifted checkpoint times after the first
timestep change. Scientific stage durations, restraint changes, minimization,
velocity transfer and configured measurement cadence remain explicit. Pilot
stage entry reinitializes the context while preserving state, matching the
original; equilibration reinitializes only when pressure-move frequency changes.

## Portable branches

An intentional portable transfer to a new lineage uses an admitted completed
endpoint, an explicit equilibration protocol, `--branch-lineage-id NEW_ID`, and
new thermostat/barostat seeds distinct from the parent's phase seeds. Its
protocol explicitly declares the required parent duration and whether a pilot
screen applies. Positions, velocities, box and time transfer; stochastic engine
state does not. The result records `portable_state_new_lineage` and false native
checkpoint equivalence. Native resume of that branch requires the same branch
ID and protocol. There is no automatic migration or inferred continuation.

## Completed endpoint and existing basic runner

Completion reloads the last native checkpoint in a new context, verifies state
and energy, then takes one disposable probe step. That probe does not extend the
exported endpoint or its trajectory. Only after it passes is `manifest.json`
published. The self-contained `wet_endpoint` contract remains compatible with
`load_prepared`, drying preparation and the analysis exporter: copied templates,
`sample.json`, molecular `system.xml`, `structure.cif`, `positions.npy`,
`velocities.npy`, `state.xml`, `checkpoint.chk`, `run.json`, and timed
`snapshots/step-*/coordinates.npz` with sibling metadata. Snapshot files are
hard-linked from committed segment files when finalizing, so finalization does
not duplicate coordinate storage. Final coordinates are retained even when the
last step is not on the regular coordinate cadence. Segment DCD files remain
uniformly timed; explicit snapshot times are authoritative across timestep
changes and partial intervals. Molecule IDs and atom spans are preserved.

The existing `wet_simulation.run.run(...)` and its `--steps` CLI still run a
single explicitly bounded unrestrained segment. They remain useful for the
original small example and do not implicitly select this staged protocol or
provide native continuation. Use `wet_simulation.protocol` for staged methods
and their restart contract.

## Prepared input boundary

Preparation takes a packed PDB/mmCIF whose residues follow configured species
order and whose atoms follow each supplied one-residue template. Packing is an
external prerequisite; no chemistry or parameters are generated. Molecular
identity, proper rigid geometry, whole-molecule ordering and periodic clearance
are independently checked. A present packed box must match the configured
orthorhombic box.

Supported templates are neutral molecules with positive masses, no virtual
sites or nonbonded offsets/global parameters, and the OpenMM `NonbondedForce`,
`HarmonicBondForce`, `HarmonicAngleForce`, `PeriodicTorsionForce` types. All
supported terms and constraints are copied with molecule index offsets. The
configured PME/cutoff/switching/dispersion settings are applied, and a COM remover
is retained. Unsupported terms and inconsistent settings fail visibly.

Optional `wet` preparation values remain `packing_min_distance_nm` (default
0.199), `packing_geometry_tolerance_nm` (0.0003), and Boolean
`dispersion_correction` (true). These are technical admission criteria. The
historical oxygen/nitrogen packing-radius rule and parameter validation are
external preparation responsibilities, as documented in the parity audit.
