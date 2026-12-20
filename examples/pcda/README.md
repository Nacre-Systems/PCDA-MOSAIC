# PCDA reference configurations

These five files demonstrate the common input format with the inherited PCDA and solvent parameter templates:

| Configuration | Solute count | Solvent counts |
| --- | ---: | --- |
| `ethanol.json` | 120 | 20,448 ETO |
| `acetone.json` | 120 | 16,206 ACE |
| `chloroform.json` | 120 | 14,859 CLF |
| `thf.json` | 120 | 14,678 THF |
| `chloroform-water.json` | 120 | 14,710 CLF + 664 HOH |

Each has its own sample and lineage identity. The mixture uses two species with role `solvent`; it needs no separate extension package. Different samples may use the same solvent while retaining distinct identities.

The composition comes from source IDs 081, 084, 087, 090 and 093. The explicit sample seeds are example seeds, not historical checkpoint identities. The original packing seeds remain in provenance. `protocols/pilot.json` and `protocols/equilibration.json` execute the historical stage schedules preserved in `historical-protocol.json`. The pilot preset retains the source pilot seed triplet; equilibration uses an explicit example triplet. Assign and record replicate seeds before a new campaign. These settings do not import historical checkpoints.

The drying examples explicitly select the historical thermal/minimized initialization, 100 ps pilot with 280–315 K mean-temperature bounds, and a 100-step disposable preflight. Runtime temperature bounds are 100–600 K. These checks screen numerical behavior; they do not establish convergence. The dry duration includes the pilot.

`PCD` is an example residue label, not a special name recognized by the methods. Its contact selection lists the 27 heavy atoms, its head selection is C25/O1/O2, and its axis is C13→C16. Those choices describe this sample. A different molecule requires scientifically appropriate selections, validated parameter templates and an appropriate time step.

The XML files hold serialized per-molecule OpenMM Systems, not force-field assignment rules. The inherited parameter provenance identifies OpenFF Sage 2.2.1 and AmberTools AM1-BCC. Parameter generation for new chemistry and force-field validation remain separate tasks. The original template provenance JSON is retained unchanged alongside the templates. Numbered source IDs refer to the separately preserved local archive, which is not included in this repository.

These are large reference compositions. Use `../synthetic` for software checks. No packed research coordinates, bulk trajectories, published figures or new results are included here.
