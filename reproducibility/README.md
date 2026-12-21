# Reproduce SPADES v1.0.0 with PCDA MOSAIC v0.2.4

This verifier checks [SPADES v1.0.0](https://doi.org/10.5281/zenodo.25456658) (Solvent-dependent PCDA Assembly, Drying, and Encounter Screening). Replay reads the saved frames, arrays and XML, rebuilds the derived records and rescores the registered paths. It runs installed code only. It requires no dynamics, new placements, private source archives or additional encounter draws.

## Installation

From the source checkout or unpacked `pcda_mosaic-0.2.4.tar.gz` on macOS arm64, use micromamba and a new environment. The [explicit lock](locks/reference-osx-arm64.explicit.txt) gives archive URLs and SHA-256 digests for all 32 packages, including CPython 3.12.14, NumPy 2.5.2 `py312hff34920_1` and SciPy 1.18.0 `py312h4519d97_0`. The [additional wheel](locks/openmm-wheel.txt) pins OpenMM 8.6.1. Provide a C++11 compiler as `c++` or `CXX` for the packaged surface-access kernel. The reference compiler is Apple clang 21.0.0. Leave approximately 1 GB for temporary files in addition to the environment and dataset.

```sh
envdir="$PWD/../pcda-mosaic-024-env"
micromamba --no-rc create -y -p "$envdir" -f reproducibility/locks/reference-osx-arm64.explicit.txt
py="$envdir/bin/python"
"$py" -I -B -m pip install --only-binary=:all: --no-deps --require-hashes -r reproducibility/locks/openmm-wheel.txt
"$py" -I -B -m pip install --no-build-isolation --no-index ".[spades]"
"$py" -I -B -m pip check
"$envdir/bin/pcda-mosaic-verify" --version
```

For a prebuilt package substitute `"$py" -I -B -m pip install --no-index /path/to/pcda_mosaic-0.2.4-py3-none-any.whl` for the source install. The same two locks are also in SPADES under `06_reproducibility/environment/`. Network access may be required to obtain the dependencies. Replay itself is offline.

**Why the build matters.** In a build comparison on the test Mac, the PyPI build of NumPy reproduced 8,899 of 16,000 starting-pose hashes. The conda-forge reference build of the same NumPy version reproduced all 16,000. The `spades` extra pins package versions. Use the explicit lock to select the exact builds. Before analysis, the verifier checks Python, NumPy, SciPy, operating system (`Darwin`) and architecture (`arm64`) against the reference. File integrity can be checked separately.

## Strict SPADES verification

Extract all SPADES stage archives together into one clean dataset root. Keep the archives and software outside that root. Set `SPADES` to the absolute path of the directory containing `VERSION` and all seven numbered directories. Choose new output paths outside the dataset and examples. The optional first command checks files only. The second performs the entire analysis and checks all four XML template sets. The third confirms byte equality. The source distribution includes the examples. When using the wheel alone, supply their path separately or omit the optional template audit.

```sh
"$envdir/bin/pcda-mosaic-verify" "$SPADES" ../verify-files --integrity-only
"$envdir/bin/pcda-mosaic-verify" "$SPADES" ../verify-full --pcda-examples examples/pcda
cmp ../verify-full/results.json "$SPADES/07_metadata/verification/results.json"
```

Expect `status=PASS`, `scope=release`, `mode=complete`, `integrity.release_integrity=PASS`, an empty `integrity.document_changes` object, `reference_exact=true` and `templates.status=PASS` when supplied. PCDA MOSAIC pins the SPADES inventory SHA-256 to `99637dbd2dbd83b0e70642d6aa943e2781a86c5794ecef92e1ba5c839d4695c8`. It checks 4,903 payloads, both inventory files, 4,864 source mappings and the original compact catalog. Finder metadata named `.DS_Store` is ignored. Links and unknown files fail. The archived compact rights notice is separate from the SPADES terms. SPADES v1.0.0 uses CC BY 4.0 for its original data. See the dataset’s RIGHTS.md for attribution and third-party terms.

The expected SHA-256 of `results.json` is `9daa0d308e9cccfee71989aca52103bd8f0bc59c3c12ff883a466013c9d299ec`. The complete SPADES command requires byte equality with the archived reference. The CLI sets numerical thread counts before importing NumPy. It creates a compact data view under the new output directory and removes that temporary input view on exit.

## Read the receipt

The `pcda_mosaic` field in `verification.json` records the software version. The `release` field identifies the dataset. Check the following fields to interpret the result. A failed stage returns a nonzero process status and leaves its partial results for inspection.

| Field | Meaning |
| --- | --- |
| `scope` and `mode` | The scope is always `release`. The mode is `complete` for numerical replay or `integrity` for a file check alone. |
| `integrity.release_integrity` | A successful inventory check returns `PASS` with an empty `integrity.document_changes` object. Any changed file in the inventory fails verification. |
| `status` | Result of the selected check. A pass in `integrity` mode covers files only. |
| `reference_exact` | Whether the complete replay dictionary equals the saved dictionary, including runtime metadata and table hashes. |

The following outputs provide supporting evidence.

| Output | Comparison |
| --- | --- |
| `templates.json` when requested | The configuration and the mapped particle and interaction records in the four saved wet systems. This tests parameter transfer without simulating the protocols. |
| `indexes/` | Nine regenerated tables checked byte for byte, including wet segments, drying records, exposures, 832 mapped oxygens and 154 contacted oxygen records. |
| `trajectory-check/supplements.json` | 44 whole-system DCDs, 2,000 reduced wet frames, the full-precision THF parent, 4,576 supplemental drying files and available deletion records. |
| `drying-curve.csv` | Every unordered PCDA pair at 787 observations. Any of the nine C25/O1/O2 distances strictly below 0.45 nm qualifies, with periodic x and y and open z. |
| `film-check/films.json` | Original PCDA assignments, 104 recovered tetramers, 416 retained repeats, 312 inter-repeat E links, maps and parameters. [Film methods](../virtual_polymerization/README.md) |
| `site-access/` | Whole-acid exposure on two grids and 606 targeted site–donor records. The checker reports exact bytes separately from the numerical tolerances. [Access methods](../functional_group_accessibility/README.md) |
| `encounters/screen.json` | All saved transform hashes, condition totals and simultaneous directional geometries. [Encounter methods](../analyte_encounters/README.md) |
| `encounters/statistics/` | Six CSVs for the initial 3,200 and full 16,000 incident salts. The smaller cohort is a subset. |
| `chloroform-example.json` | Trace `chloroform-4-829` from its film oxygen through chain 19, repeat 1 and PCDA 27 to original atom 1888 and wet segment 0495, frame 0. |
| `results.json` | Full scientific result in the schema of `07_metadata/verification/results.json`. |

Verification also checks the 832 oxygen identities against native and product atom records, the 154 contact rows, the lower exit plane for unobstructed paths and distinct units meeting each 10 nm criterion in every film–salt condition. Across the 16 conditions, 118 units met the direct criterion by 10 nm and 10 met the directional criterion by that distance.

## Interpretation

The geometries encode one selected parent per solvent. Retained tetramers number 30 for chloroform, 27 for acetone, 20 for THF and 27 for ethanol. Chloroform, acetone and THF retained 6, 8 and 14 solvent molecules in fixed-composition holds after active drying. Ethanol reached its time cap with 14 molecules remaining, above its target of nine. Reconstruction excluded residual solvent. Coordinates exist for four of 1,200 scheduled hold times. The dataset supplies 44 of 2,461 historical wet segments and 4,576 supplemental drying coordinates. THF lacks complete deletion records for adjacent delivered frames. The verifier neither fills these gaps nor infers convergence.

The accessibility analysis found 408 of 416 acids above 0.10 nm². Of the exposed sites, 113 admitted a targeted pose. One additional site below the cutoff also admitted a pose. The randomized screen found 7,937 hits, 140 direct contacts and 11 directional contacts in 16,000 approaches. All rates are conditional on the saved specimens. No binding energies, wet dynamics, residence times or independent solvent replicates enter these results.

## Source coverage

The [SPADES source crosswalk](../docs/spades-implementations.csv) covers 28 Python files and one C++ source file. PCDA MOSAIC adapts 12 programs, replaces three earlier implementations and includes the exact path kernel. Eight historical builders depend on private archives, three utilities assemble older packages and two scripts produce figures. Their roles and available numerical checks are listed individually. SPADES also contains a compiled `vertical.dylib`. PCDA MOSAIC never loads or distributes this historical binary.
