# Configurable mobile-film drying and restart protocols

This module implements fixed-area free-standing film preparation, bounded fresh
runs, verified native resume/continuation, and explicit portable-state migration.
It generalizes preserved sources 039–043 and their restart tests without importing
or editing those originals. Species roles and templates determine composition;
there are no solvent-name or fixed-count branches. Tests use artificial neutral
molecules and OpenMM Reference. They do not establish material behavior.

From the publication folder:

```sh
python -m drying_simulation.mobile prepare wet-endpoint film --lineage-id sample-A-drying-1
python -m drying_simulation.mobile run film drying-run --platform Reference
python -m drying_simulation.mobile resume film drying-run
python -m drying_simulation.mobile continue film drying-run drying-extension --additional-duration-ps 1000
python -m drying_simulation.mobile migrate film drying-extension portable-branch --additional-duration-ps 1000 --lineage-id sample-A-portable-1 --seed 1729 --platform Reference
python -m drying_simulation.mobile resume portable-branch/prepared portable-branch
```

`prepare` accepts verified `wet_prepared` or `wet_endpoint` bundles. A prepared
packing is not an equilibrated endpoint. Preparation requires a distinct drying
lineage and preserves the parent lineage, manifest hash and input bytes. Every
new destination must be absent; `resume` is the only operation using an existing
run destination. The Python APIs are `prepare_film`, `load_film`, `run_fresh`,
`run_resume`, `continue_run`, and `migrate_run` in `drying_simulation.mobile`.

## Physical method

- Each template residue is one connected molecule. Every solute is protected;
  every solvent species, including a mixture, is removable. Original integer
  molecule IDs and source atom indices survive collection and all restarts.
- The supported model has finite orthorhombic boxes, positive mobile masses,
  individually neutral molecules and one standard PME nonbonded force. Projection
  preserves surviving nonbonded parameters/exceptions, bonds, angles, periodic
  torsions, constraints and center-of-mass removal. Unsupported force classes,
  virtual sites, parameter offsets, invalid indices and partial molecules fail.
- Molecules are unwrapped as wholes. Vacuum opens along z without changing
  internal coordinates or lateral area. The ordinary bulk Monte Carlo barostat
  is removed. A neutral Yeh–Berkowitz dipole correction is added; the homogeneous
  bulk dispersion correction is disabled. These historical choices do not
  establish the finite-size accuracy or a physical evaporation rate.
- Collection planes stay at film center plus/minus half the original z length
  plus `drying.vapor_gap_nm`. A solvent molecule is removed only when every atom
  is beyond the same plane. Surviving coordinates, velocities and parameters are
  transferred, with positional/velocity constraints applied at Context creation.
- The timestep, temperature, friction, geometric margins, collection/save
  intervals, duration and stopping threshold are explicit sample inputs.
  `periodic_z_margin_nm` and `solute_collection_margin_nm` must be positive; the
  latter must be smaller than the vapor gap. All intervals are integer timesteps;
  duration and save intervals must be collection-aligned. Optional
  `temperature_bounds_K` applies a strict instantaneous numerical temperature
  guard. Finite energy/coordinate checks, fixed-box checks and solute/periodic-z
  clearance guards run at every collection observation.

Deletion rebuilds the thermostat with the positive signed-32-bit seed
`1 + (seed_base + absolute_step - 1) % 2147483647`, as in source 041. That rebuild
is a recorded stochastic reset. Native resume preserves the saved construction
seed and RNG state; migration deliberately begins a new stochastic lineage.

## Fresh initialization and pilot

The default fresh behavior preserves verified wet velocities when supplied,
otherwise drawing velocities with `seeds.velocities`. It does not silently add a
minimization or thermal pilot. The historical source-039 choices are explicit:

```json
{
  "temperature_bounds_K": [100, 600],
  "initialization": {
    "velocity_mode": "thermal",
    "minimize_tolerance_kj_mol_nm": 10,
    "minimize_max_iterations": 100,
    "pilot_duration_ps": 100,
    "pilot_temperature_bounds_K": [280, 315],
    "preflight_steps": 100
  }
}
```

Place these fields under `drying`; include the pilot within `duration_ps`.
The production thermal seed is `seeds.thermostat + 1`, wrapped into the supported
positive range. Production applies constraints, minimizes with the configured
finite iteration cap, then draws thermal velocities with that same seed. The
separate disposable fresh probe uses the base thermostat seed, at most 20
minimization iterations, the configured probe length, a retained-solute mobility
check and native checkpoint reload. Its motion is discarded before production.

Collection remains active during the pilot. The pilot must end on a collection
boundary. Its mean-temperature gate uses all committed and current pilot
observations, including after a native pause/resume; a numerical pilot pass is
not a convergence claim. Resumes and extensions do not repeat initialization,
minimization, thermalization or an already completed pilot.

CPU defaults to two threads. CUDA defaults to mixed precision, device 0 and
`DisablePmeStream=true`, matching source 041. Override individual settings with
`platform_properties={...}` or repeated `--platform-property NAME=VALUE`; actual
properties, including device names, are recorded. Native restore requires the
same actual platform properties, engine version/binary and host fingerprint.
Read-only device names are checked but not passed as constructor options.

## Native continuation and portable migration

Native resume verifies the copied-input manifest, sample/configuration identity,
source System, code hashes, runtime fingerprint, all committed file hashes,
numbered segment chain, durable progress receipt, molecular/atom IDs, count,
fixed box, time, reconstructed System and serialized integrator/seed. It then
loads only the native checkpoint and compares positions, velocities, time,
parameters, geometry and energy/forces against the portable records. It never
falls back to portable state after a binary load failure. Completed runs are
verified and returned without rewriting their files; rejected restores preserve
an existing completed status.

`continue_run(..., additional_duration_ps=...)` requires a verified completed
parent and a positive finite collection-aligned duration. The new cap is the
parent's **actual committed endpoint** plus that duration. An optional
`stop_when_solvent_at_most` may retain or tighten the parent's threshold and must
leave work to do. The exact amendment is recorded; physics/settings remain
locked. Arbitrary explicit tightening generalizes the archived 99-to-9 case,
without carrying that solvent-specific allowlist into reusable methods.
The current sample contract always enables the specified stopping threshold;
zero remaining molecules yields `SOLVENT_DEPLETED`, a positive threshold yields
`SOLVENT_TARGET_REACHED`, and exhaustion of duration yields `TIME_CAP_REACHED`.

Continuation copies the verified parent checkpoint and identity into `restart/`
and `parent-input.json`, so subsequent native resume does not need the old run
folder. The copied binding is checked on every resume. A disposable native probe
runs before continuation and unfinished native resumes; it advances at most 100
steps and no more than one collection interval, checks the numerical guards,
then verifies checkpoint reload. Production restores independently.

`migrate_run` additionally requires an explicit distinct lineage, a new positive
signed-32-bit thermostat seed and target platform. It never loads the parent's
binary checkpoint. It verifies the parent's portable state against the coordinate
archive and compares its potential energy and forces to the recorded parent
reference before the disposable probe. Limits retained from source 041 are:

- Energy difference ≤ `max(1 kJ/mol, 1e-5 × abs(reference energy))`.
- Force RMS difference ≤ `max(0.01 kJ/mol/nm, 1e-4 × reference force RMS)`.

A rejected comparison or probe commits no production segment. A successful
migration starts at the same saved positions, velocities, box, parameters and
time, but with a new RNG stream. Its new native checkpoints support ordinary
native resume. `prepared/` is a self-contained film bundle with the new lineage
and sample identity; use the returned `prepared_dir` for later resume and analysis
export. The original source atoms and molecule IDs remain valid against that
bundle's initial structure. Archived campaign packets and old first-pass output
layouts are not implicit native-import formats; native XML/construction identity
is deliberately strict. An explicit, separately verified adapter would be needed
for those historical bytes.

## Operational bounds and files

Optional `drying.minimum_free_gib`, `drying.runtime_free_gib`, and
`drying.runtime_limit_hours` specify admission free-space floor, running floor and
per-attempt wall-clock limit. API/CLI `minimum_free_gib` and `runtime_limit_hours`
can override operational limits without changing the physical configuration.
Before creating any fresh/continuation destination or running a disposable
probe, storage admission reserves estimated initial/checkpoint/state/force files
and the remaining bounded output with a 25% margin plus the admission floor.
Running/resume checks project remaining saves and the relevant free-space floor.
Even a zero configured floor retains the computed output reservation.

A nonblocking filesystem lock permits one writer per run. Time-limit pauses
occur at committed boundaries; a zero limit pauses after the next commit, useful
for disposable restart checks. Disk shortage produces `PAUSED_DISK_LIMIT` on an
existing run and refuses a new run before output creation. CLI pauses exit 75;
completion exits 0. No custom signal handler is installed: abrupt termination
resumes from the latest committed point, discarding uncommitted dynamics.

Each atomic `segment-<absolute-step>` contains coordinates/velocities, original
IDs, box and time; native checkpoint; serialized System, integrator and portable
State; an energy/force reference; interval-only metrics/removals; and hashed
metadata with sequence number and predecessor hash. Files are flushed before
directory rename. `progress.json` anchors the last durable commit, rejecting
truncated tails while accepting a complete commit that reached disk before its
receipt update. Incomplete `.pending-*` directories remain for inspection and
are never promoted or reused. A sole verified initial commit can recover if its
first receipt write was interrupted, provided status claims no later progress.

Top-level `metrics.json` and `removals.json` are reconstructed at pause/completion;
the segment records are authoritative. Metrics observe energy before collection
and record flux per two-sided lateral area and interval; checkpoint state is
saved after collection/rebuild. `final.cif`, `final-system.xml`, `final-state.xml`
and their hashes are bound to a `COMPLETED` status. A crash after the last segment
but before final status can regenerate those final files without advancing MD.

```sh
python -m unittest tests.test_drying_projection tests.test_drying_geometry tests.test_drying_run tests.test_drying_restart -v
```

Checks cover exact tiny Reference native continuation and pause/resume against
uninterrupted dynamics, deletion, constraint application, identity/physics/runtime
and corruption rejection, seed policy, pilot gates, migration admission/failure,
locks, projected disk admission, atomic receipt recovery and CLI paths. GPU
checkpoint portability and long production campaigns have not been executed.
No convergence, dry-film formation, reaction, polymerization or solvent-memory
conclusion is inferred from successful software execution.
