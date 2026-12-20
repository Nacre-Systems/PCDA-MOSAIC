# Runtime evidence

For the saved-data replay of SPADES v1.0.0 with PCDA MOSAIC v0.2.3, use the [locked installation](../reproducibility/README.md#installation). The notes below describe the earlier development environment.

## Historical preparation checks

`requirements-tested.txt` records the versions available for the local software checks on 2026-11-02. `verified-local-runtime.json` records Python and platform information. No environment was installed or upgraded for this work.

The historical Linux/CUDA pin list remains preserved in source snapshot 103, and historical requirements in snapshot 105. Historical production used OpenMM 8.5.2; local preparation tests use OpenMM 8.6. A binary checkpoint is not portable merely because an OpenMM version range accepts both installations.

The active package needs Python, NumPy, SciPy and OpenMM. It does not call cloud tools, assign new force-field parameters or invoke Packmol. Supply validated single-molecule PDB/XML templates and a packed PDB/mmCIF to wet preparation. Full force-field assignment tooling and the historical GPU environment must be specified separately for any attempt to regenerate the original molecular simulations. Saved-data verification uses the archived inputs directly.
