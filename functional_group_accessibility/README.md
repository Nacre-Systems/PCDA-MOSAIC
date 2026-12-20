# Whole-acid exposure and targeted salt access

This module replays two geometric measurements on the four frozen SPADES films. Each original PCDA supplies one neutral COOH. Film-local identities use the preparation solvent and zero-based PCDA index together.

## Run from the installed package

```python
from pathlib import Path
from functional_group_accessibility import verify

report = verify(Path("SPADES-v1.0.0"), Path("new-site-replay"))
```

Use an existing SPADES root and a new output directory outside it. This check validates the archived site evidence, salt definitions, film coordinates and system inputs for this stage. Verification of the complete release inventory is separate. The package compiles its own SHA-256-checked `vertical.cpp` using a C++11 compiler (`c++` or the executable in `CXX`) in a temporary directory. It never loads the archived shared library or executes scripts from SPADES. The native build targets macOS and Linux.

## Measurement definitions

* **Exposure** sums solvent-accessible surface area over the acid carbon, two oxygens and hydroxyl H. All film atoms occlude a probe of radius 0.14 nm. Atomic radii are 0.120 nm for H, 0.170 nm for C and 0.152 nm for O. Spherical Fibonacci grids contain 3,840 and 960 points per atom. Both use minimum images in x and y with open z. The cutoff is strictly greater than 0.10 nm². This single-frame quantity can include cavities, lateral areas and either surface.
* **Targeted access** tests every carbonyl O, including sites below the area cutoff. A real N–H donor from an intact salt points to O at a nitrogen–oxygen distance of 0.32 nm. Each donor hydrogen contributes one vertical direction and 32 upper-hemisphere directions at eight axial rolls. Only the outward carbonyl half-space qualifies. A vertical path from above must preserve the minimum separation for every salt–film atom pair. The floor is 0.35 times the sum of the two sigma values, with a minimum of 0.250 nm for heavy pairs. Exact equality is allowed. The two donors of the 2:1 salt are considered separately with both cations and the anion retained.
* **Pre-existing contacts** record OH donors from other repeats with O···O ≤ 0.35 nm and O–H···O ≥ 150°. They do not exclude sites.

## Outputs and provenance

`sites.csv` gives area estimates, identities and clear pose counts. `witnesses.csv` records the first passing pose per site and donor arm, including its indices, angle, distance and independently checked path clearance. `summary.csv` counts sites in each preparation. `access-verification.json` reports numerical and exact-byte agreement separately. Identity fields, counts and decisions must match exactly. The floating comparisons allow 10⁻¹² in the recorded area and distance units, and 10⁻⁵ degrees for the near-linear angle.

The reference implementation is SPADES `06_reproducibility/scripts/replay_access.py`. The packaged path kernel matches `04_functional_group_accessibility/site_accessibility/vertical.cpp` byte for byte. A missing fit leaves unsampled orientations and paths unresolved. Targeted placements have different denominators from randomized encounters. Neither experiment measures retention, binding free energy or independent preparation variability.
