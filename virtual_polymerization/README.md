# Reconstructing the four frozen PCDA films

The package reads the solution parents and fixed-topology reconstruction records in the four-solvent SPADES dataset. All replay code runs from PCDA MOSAIC. The arrays and XML remain external. Use the full PCDA MOSAIC replay for the dataset inventory and checksum checks.

```python
from pathlib import Path
from virtual_polymerization import reconstruct, verify

dataset = Path("SPADES-v1.0.0")
film = reconstruct(dataset, "chloroform")
print(film.positions_nm.shape, film.e_deviations_deg.max())
print(film.identity_ledger[0, 1])
print(film.omitted_chain_ids1)

# Use a new directory outside the data tree.
report = verify(dataset, Path("film-results"))
print(report["totals"])
```

Choose `chloroform`, `acetone`, `thf` or `ethanol`. Each `Film` carries the recovered coordinates, periodic cell lengths, original PCDA IDs, unwrapped parent positions, product identity ledger, template, residual solvent omissions, omitted quartet IDs and E deviations. Axis 0 follows `chain_ids1`. This index is a row number and can differ from the one-based chain ID. A particle's zero-based film index is 280 times its row plus its template column. Atomic source indices refer to the solvent-specific wet topology. Added hydrogens have source index −1 and no parent coordinates.

## Checks against saved records

1. The parent CIF supplies the identities and bonds of the 120 original PCDA molecules. Residual solvent atoms must match the explicit omission record. All solvent removal here is bookkeeping for the saved descendant.
2. `directed_quartets` uses the lowest unused PCDA ID to begin each group. It links C13 to the closest unused C16, with periodic images in x and y and direct z. Ties favor the lower ID. All 30 proposed quartets in each film are checked against the assigned IDs and images, the 90 directed pre-fit distances and the retained, rejected or unattempted records.
3. `load_tetramer` checks the neutral H₄-capped C₁₀₀H₁₇₂O₈ model. The repeat backbone has C13–C14≡C15–C16, with three inter-repeat C13=C16 double bonds. Each of the four carboxylic acids retains its proton. Two new hydrogens cap the first C16 and two cap the last C13. The saved model uses OpenFF Sage 2.3.0 and AshGC partial charges.
4. `rigid_fit` recomputes the proper least-squares rotation and translation using all 108 corresponding heavy atoms. The saved fit must agree within 10⁻¹⁰ nm. `placed_coordinates` uses the original binary64 fit and applies the recorded native shift (maximum 2 nm) followed by the change of coordinate frame. The resulting coordinates must match the archived array and digest exactly. Each film must fit its recorded walls. All 279 bond lengths per chain must agree with the template within 10⁻¹⁰ nm. `e_deviations` checks the C14–C13=C16–C15 dihedrals against the 15° limit from trans.
5. `verify` compares XML masses, valence terms and nonbonded parameters across copies and specimens. It checks mapped charges in the nonbonded and slab terms, the model bond graph, one exception per pair within three bonds, and zero electrostatic and Lennard-Jones interactions within two bonds. It writes the SPADES-compatible report to `films.json`.

The analysis checks saved placements. It performs no new packing search, solvent simulation, reaction modeling or force-field optimization. The original 0.15 nm reactive-displacement test is separate from the 2 nm placement limit. The reconstructed films do not establish feasible topochemical conversion, preserved native contacts, polymerization yield, physical model validity or equilibrium.

The primary reference implementation is the SPADES program `06_reproducibility/scripts/verify_films.py`. The assignment and fitting conventions follow `07_metadata/provenance/rc1/films/README.md`. PCDA MOSAIC additionally recomputes the ordered quartets, checks the saved rigid fits and derives exclusions from graph distances.
