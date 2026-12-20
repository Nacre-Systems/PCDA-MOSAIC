# Frozen-film salt encounters

PCDA MOSAIC reconstructs the 16,000 registered rigid approaches in SPADES. The four solvents each contributed **one frozen film**. The results measure geometric access conditional on these specimens. They cannot establish retention, binding affinity or between-film uncertainty.

## Use the saved records

The PCDA MOSAIC reproducibility runner creates a temporary compact view from SPADES’s verified source map. It calls `analyte_encounters.verify(root, core, output)`, where `root` is the SPADES directory, `core` is the temporary compact view and `output` is a new directory outside both. The module reads data from the supplied paths and executes only its installed Python code. No molecular engine, charge assignment or fresh encounter draws are needed.

- `screen.json` contains the 16 condition totals, the number of checked starting poses and 11 simultaneous directional contacts, including atom identities, distances and angles.
- `statistics/original-3200/` and `statistics/final-16000/` each contain `film-exposure.csv`, `encounter-rates.csv` and `mapped-site-rates.csv`. The verifier compares the six regenerated tables byte for byte and records their hashes in `statistics/statistics-check.json`.
- `analyte_encounters.replay(core)` returns the screen dictionary alone. It checks archived starting coordinates, independently verifies path segments and compares the scores to the incident, cation and oxygen records. Bitwise coordinate hashes can depend on the NumPy and SciPy builds.

## Counting and scoring

Each film received 1,000 approaches per salt. Methamphetamine, ketamine and MDMA hydrochlorides alternate R and S. Amphetamine sulfate includes both cations and a sulfate in each approach. **One complete formula unit counts once**, even when both cations hit or both oxygens are contacted. In each of the 16 conditions, trials 1–200 form the original subset within trials 1–1,000. Pooling these tables would double-count 3,200 units. The replay restores the original per-bank offsets before checking the subset digests.

Each stored active xyzw quaternion rotates the mass-centered template. Its translation uses fractional lateral coordinates and the saved z position in nm. The intact salt moves along the normalized registered direction with lateral periodicity and open z. All atoms contribute to steric exclusion. The pair floor in nm is the greater of 0.35 times the sum of atomic sigma values and 0.25 for a heavy pair (zero otherwise). The scored path includes the boundary at the first obstruction or ends when every cation heavy atom passes 1 nm below the lowest film atom. A counterion alone can halt a path.

| Event | Criterion at a reachable position |
|---|---|
| Hit | Cation heavy atom within 0.40 nm of a film heavy atom |
| Direct | Protonated nitrogen within 0.35 nm of either COOH oxygen |
| Directional | Carbonyl oxygen within 0.35 nm of that N and a simultaneous bonded N–H···O angle ≥150° at H |

The closest N···O distance may occur at a different travel distance from the largest angle. PCDA MOSAIC checks the simultaneous geometry. The separate 10 nm window uses each cation’s individual lower exit and the common steric stop. An incident unit is a hit when any cation hits by 10 nm, a miss when all cations have missed and otherwise unresolved. The primary totals use the full path.

`statistics.py` checks the oxygen ledger against the matched COOH exposure tables, deduplicates contacts by incident ID and reproduces 95% Wilson intervals. A zero conditional denominator gives blank rate and interval fields. Join sites using film and zero-based original PCDA identity. Chain and repeat labels are one-based.

## Method lineage

`geometry.py` and `replay.py` adapt the geometry and replay kernels under SPADES `06_reproducibility/scripts/rc1/encounters/`. The 10 nm cation-window check follows the original registered screen extension. `statistics.py` adapts SPADES `06_reproducibility/scripts/replay_stats.py`. Tests include a periodic crossing, a counterion-only obstruction, two cation exits, an exact distance tangent and incident-unit deduplication.

The endpoint check independently locates the last cation heavy atom 1 nm below the film for unobstructed paths. The 10 nm counts deduplicate salt IDs within each condition and use the simultaneous directional flag for that travel window.
