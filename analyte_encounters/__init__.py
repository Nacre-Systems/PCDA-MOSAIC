"""Reproduce registered frozen-film approaches and their conditional statistics."""

import json
from pathlib import Path

from reproducibility.integrity import compare_exact
from reproducibility.paths import external_output

from .replay import replay
from .statistics import verify_statistics

__all__ = ["replay", "verify"]


def verify(root: Path, core: Path, output: Path) -> dict:
    """Rescore the dataset from its verified compact view, then compare both nested cohorts."""
    root, core = Path(root).resolve(strict=True), Path(core).resolve(strict=True)
    output = external_output(output, root, core)
    output.mkdir(parents=True, exist_ok=False)
    screen = replay(core)
    saved = root / "07_metadata/provenance/rc1/verification/reproduced-screen.json"
    compare_exact(screen, json.loads(saved.read_bytes()), "screen")
    (output / "screen.json").write_text(
        json.dumps(screen, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    stats = verify_statistics(root, core, output / "statistics")
    expected = json.loads((root / "07_metadata/verification/results.json").read_bytes())
    compare_exact(stats, expected["statistics"], "statistics")
    return {"screen": screen, "statistics": stats}
