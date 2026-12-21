# PCDA MOSAIC

**Molecular Organization, Surface Accessibility and Interfacial Contacts**

PCDA MOSAIC traces 10,12-pentacosadiynoic acid (PCDA) from solution preparation through solvent removal and film reconstruction. It measures which carboxyl groups are exposed and where intact analyte salts can make contact with a frozen film.

**PCDA MOSAIC v0.2.4** verifies [**SPADES v1.0.0**](https://doi.org/10.5281/zenodo.25456658) (Solvent-dependent PCDA Assembly, Drying, and Encounter Screening). Use the [replay guide](reproducibility/README.md) for installation, exact input checks and expected results. The [SPADES implementation inventory](docs/spades-implementations.csv) maps all 29 archived source files to their roles.

Each solvent contributes one frozen specimen. The analyses describe those specimens and registered approach geometries. They cannot establish a replicated solvent effect, reaction yield, retention, binding affinity or sensor response.

## Included methods

| Folder/file | Purpose |
| --- | --- |
| `workflow_config.py` | Shared sample identities, species roles, counts, selections, settings and input hashes |
| `wet_simulation/` | Template assembly, staged pilot/equilibration, native resume and portable branches |
| `wet_analysis/` | Coordinate export, molecule contacts, cluster statistics, orientation and stationarity diagnostics |
| `drying_simulation/` | Film opening, solvent removal, fresh pilot, native resume/continuation and portable migration |
| `drying_analysis/` | Exposure and contact/orientation memory with sampling-aware crossing bounds |
| [virtual_polymerization](virtual_polymerization/README.md) | Directed PCDA assignments, rigid fits, saved placement recovery, identity maps and finite-chain chemistry |
| [functional_group_accessibility](functional_group_accessibility/README.md) | Whole-COOH exposure at two resolutions and targeted salt access from above |
| [analyte_encounters](analyte_encounters/README.md) | Continuous paths, geometric contacts and statistics for the original and expanded cohorts |
| [reproducibility](reproducibility/README.md) | Release checks, wet XML parity, trajectory coverage, linked indexes and numerical replay |
| `examples/pcda/` | Four solvent configurations, one mixture and unchanged parameter templates |
| `examples/synthetic/` | Tiny artificial fixture for checking software without a research campaign |
| `tests/` | Configuration, physical-construction, identity, analysis and integration checks |
| `docs/` | Configuration guide, method comparison and validation records |
| `environment/` | Recorded local test environment and version pins |

The original working sources are preserved separately. Historical source snapshots (`_sources/`) and the local copying inventory (`provenance/`) are excluded from this repository and package distributions. Active methods do not import them. Molecular-template provenance is retained under `examples/pcda/templates/`. Published figures, render assets and bulk trajectories are outside this repository.

## Reproduce the four-solvent analysis

Use the [locked Apple silicon environment](reproducibility/locks/reference-osx-arm64.explicit.txt) and the [OpenMM wheel hash](reproducibility/locks/openmm-wheel.txt). The exact binary builds matter for the 16,000 starting-pose hashes. Follow the [installation steps](reproducibility/README.md#installation) from the unpacked source distribution. Extract all SPADES stage archives together into one clean dataset root. Set `SPADES` to the directory containing `VERSION` and the seven numbered directories. Choose a new results folder outside that root.

```sh
"$envdir/bin/pcda-mosaic-verify" "$SPADES" ../pcda-mosaic-spades-results --pcda-examples examples/pcda
cmp ../pcda-mosaic-spades-results/results.json "$SPADES/07_metadata/verification/results.json"
```

The strict check covers all 4,903 payloads, 4,864 source mappings and four wet template sets. It reads saved records without running dynamics or executing code from the dataset. SPADES requires a byte-for-byte match to the archived result.

## Prepare a new wet or drying study

The [tested versions](environment/requirements-tested.txt) and [runtime notes](environment/README.md) describe the software environment. The preparation workflow starts with supplied templates and packed coordinates. Its reference schedule includes a 200 ps wet pilot, 6 ns restraint release and 300 ns free sampling. See the [source parity audit](docs/protocol-parity-audit.md) and [earlier validation record](docs/protocol-validation.md). New seeds and runtime limits require their own provenance.

Each sample JSON contains explicit species, roles (`solute`/`solvent`), molecule counts, per-molecule PDB/XML templates, atom selections, seeds, box dimensions, simulation settings and analysis thresholds. A mixture is simply multiple solvent entries. The wet and drying protocols take the molecule counts and selections from the sample. The saved-data replay checks the specific four-solvent cohort.

Read the [configuration guide](docs/configuration-guide.md) and the module READMEs before running a new sample. Supplied templates must describe supported, neutral, fixed-topology molecular systems. General input handling does not establish force-field validity or suitability for every material.

Validate the example configuration from this folder.

```sh
python workflow_config.py examples/synthetic/sample.json
```

To exercise every wet stage using deliberately shortened artificial inputs, use new output paths:

```sh
python -m wet_simulation.prepare examples/synthetic/sample.json examples/synthetic/packed.cif outputs/wet-prepared
python -m wet_simulation.protocol outputs/wet-prepared outputs/pilot --protocol examples/synthetic/protocols/pilot.json --platform Reference
python -m wet_simulation.protocol outputs/pilot outputs/wet-run --protocol examples/synthetic/protocols/equilibration.json --platform Reference
```

Continue that artificial check through the other stages:

```sh
python -m wet_analysis.export --sample outputs/wet-run/sample.json --structure outputs/wet-run/structure.cif --frames outputs/wet-run/snapshots/step-*/coordinates.npz --output outputs/wet-analysis-input
python -m wet_analysis --sample outputs/wet-run/sample.json --coordinates outputs/wet-analysis-input/coordinates.npz --topology outputs/wet-analysis-input/topology.json --output outputs/wet-analysis.json
python -m drying_simulation.mobile prepare outputs/wet-run outputs/film --lineage-id synthetic-dry-1
python -m drying_simulation.mobile run outputs/film outputs/dry-run --platform Reference
python -m wet_analysis.export --sample outputs/film/sample.json --structure outputs/film/structure.cif --frames outputs/dry-run/segment-*/coordinates.npz --output outputs/dry-analysis-input --periodic-axes 0 1
python -m drying_analysis --sample outputs/film/sample.json --coordinates outputs/dry-analysis-input/coordinates.npz --topology outputs/dry-analysis-input/topology.json --output outputs/dry-analysis.json
```

The few saved frames only check software connections; they cannot establish a scientific timescale. Exposure uses the explicit radius choices in the sample and accounts for solute-only occlusion. See the analysis READMEs for the input contracts and interpretation limits.

Preparation expects an already packed PDB or mmCIF with molecules ordered as in the sample configuration. It validates molecular geometry and periodic inter-molecular clearance. Parameter assignment and packing generation remain separate prerequisites.

The full-duration reference presets are `examples/pcda/protocols/pilot.json` and `equilibration.json`. They match the preserved stage definitions; the synthetic presets use four steps per stage and explicitly relaxed software-test screening bounds. Do not interpret the synthetic runs as equilibration evidence. The older `wet_simulation.run --steps` command remains a single unrestrained segment; use `wet_simulation.protocol` for staged execution and restart.

For a paused wet protocol, repeat its command with `--resume`. Drying provides separate `resume`, `continue`, and `migrate` commands:

```sh
python -m drying_simulation.mobile resume outputs/film outputs/dry-run
python -m drying_simulation.mobile continue outputs/film outputs/dry-run outputs/dry-extended --additional-duration-ps 0.002
python -m drying_simulation.mobile migrate outputs/film outputs/dry-extended outputs/dry-branch --additional-duration-ps 0.002 --lineage-id synthetic-portable-1 --seed 79 --platform Reference
```

Native resume uses the existing run directory. Every new run, continuation or migration needs a new destination. Physical input, checkpoint, runtime and molecular identity checks must pass; a failed native load never triggers an automatic portable fallback. A portable branch requires a new lineage and seed, validates the transferred state, and writes its own `prepared/` bundle for later resume and analysis. See the module READMEs for operational bounds and complete commands.

## Validation and scope

The saved-data test suite uses synthetic fixtures and numerical comparisons. It can run without a simulation engine.

```sh
python -m unittest discover -s tests -p 'test_spades*.py' -v
```

The separate full software suite includes short molecular simulation tests. Run it only when those calculations are intended.

```sh
python -m unittest discover -s tests -v
```

Four source-comparison tests skip in this repository because they require the separately preserved local source archive. Their local results are recorded in the [validation record](docs/protocol-validation.md). The remaining tests exercise configuration, physical construction, analysis and shortened restart workflows.

The saved-data workflow verifies the supplied frames and analysis records. Full trajectory regeneration and production GPU validation remain separate work. Native checkpoints restore the committed state; bitwise identity with an uninterrupted stochastic NPT trajectory is not promised. Historical campaign checkpoint layouts are not silently imported by these APIs. Short software checks do not establish equilibration, realistic evaporation kinetics, polymerization or sensing performance.

## Citation and rights

Cite [PCDA MOSAIC v0.2.4](CITATION.cff) and [SPADES v1.0.0](https://doi.org/10.5281/zenodo.25456658) separately. The DOI [10.5281/zenodo.25451234](https://doi.org/10.5281/zenodo.25451234) identifies only the earlier **PCDA MOSAIC v0.2.3** software release.

PCDA MOSAIC is available under the [MIT License](LICENSE), copyright 2026 Nacre Systems. Hojin Seo, Brian Yu, Soohyun Lee and Juyeon Yu are the creators of SPADES v1.0.0. The original dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the dataset’s RIGHTS.md for third-party terms.
