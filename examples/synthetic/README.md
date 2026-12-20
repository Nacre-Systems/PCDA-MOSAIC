# Tiny artificial software fixture

`sample.json` and `packed.cif` describe three MAT molecules and four BTH molecules in a 6 nm cubic box. Every molecule has two carbon sites with opposite charges and a harmonic bond. These artificial parameters have no chemical interpretation.

The names, counts and topology differ from PCDA. The fixture tests configuration, parameter assembly, local execution, molecule retention and analysis without launching a research campaign. The drying duration is four 1 fs steps. Passing this check does not establish equilibration, realistic evaporation or transferability to a new material.

`protocols/pilot.json` and `protocols/equilibration.json` exercise all wet stages with four steps per stage: 0.05 ps pilot and 0.048 ps equilibration. Their pilot screen is deliberately broad for an artificial software fixture. The full-duration, strict-screen reference presets are in `../pcda/protocols`; no test runs those full durations.

All coordinates are in nanometres in numerical arrays; PDB coordinates follow the PDB angstrom convention. OpenMM readers handle that conversion.
