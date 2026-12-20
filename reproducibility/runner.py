"""Verify the SPADES inventory and replay the supplied scientific evidence."""

import argparse
import os
import platform
import sys
import tempfile
from pathlib import Path

from . import __version__, indexes
from .integrity import (
    PROVENANCE, SPADES, audit, check, compare_exact, core_view, read, write_json,
)
from .paths import external_output

THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
)


def check_environment(observed, expected):
    """Require the recorded versions and platform before replay."""
    compare_exact(observed, expected, "reference.environment")


def replay(root, output):
    """Use installed PCDA MOSAIC code exclusively. Call after verifying the input manifest."""
    import numpy as np
    import scipy

    import analyte_encounters
    import functional_group_accessibility
    import virtual_polymerization

    from . import histories, lineage, trajectories

    reference = read(root / "07_metadata/verification/results.json")
    baseline = root / PROVENANCE / "rc1/verification"
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.system(),
        "architecture": platform.machine(),
    }
    check_environment(environment, reference["environment"])
    result = {"environment": environment}
    print("Regenerating indexes, wet parents and drying curve", flush=True)
    result["index_rows"] = indexes.verify(root, output / "indexes")
    with tempfile.TemporaryDirectory(prefix="inputs-", dir=output) as tmp:
        core = core_view(root, Path(tmp) / "core")
        histories.verify_catalog(core)
        result["parents"] = histories.verify_parents(core)
        curve = output / "drying-curve.csv"
        result["drying_curve_rows"] = histories.drying_curve(core, curve)
        check(
            curve.read_bytes() == (baseline / "reproduced-drying-curve.csv").read_bytes(),
            "Drying curve",
        )
        print("Reconstructing saved film placements", flush=True)
        result["films"] = virtual_polymerization.verify(root, output / "film-check")
        print("Recomputing whole-acid exposure and targeted paths", flush=True)
        result["accessibility"] = functional_group_accessibility.verify(
            root, output / "site-access"
        )
        print("Rescoring registered paths and both cohorts", flush=True)
        reports = analyte_encounters.verify(root, core, output / "encounters")
        screen = reports["screen"]
        compare_exact(screen, read(baseline / "reproduced-screen.json"), "screen")
        result.update(
            screen=screen["totals"],
            pose_hashes=screen["checked_pose_hashes"],
            statistics=reports["statistics"],
        )
        trace = lineage.chloroform(root, core, screen)
        compare_exact(trace, read(baseline / "chloroform-example.json"), "ancestry")
        result["example"] = trace["contact"]["id"]
        write_json(output / "chloroform-example.json", trace)

    print("Reading wet trajectories, drying frames and deletion logs", flush=True)
    records = trajectories.verify(root, output / "trajectory-check")
    check(records["status"] == "PASS", "Trajectory coverage")
    result["trajectory_checks"] = {k: records[k] for k in ("wet", "drying")}
    write_json(output / "results.json", result)
    compare_exact(result, reference, "SPADES reference")
    return {"reference_exact": result == reference, "replay": result}


def verify(root, output, *, integrity_only=False, examples=None):
    """Verify the sealed SPADES dataset without changing the inputs."""
    check(__debug__, "Use Python without optimization")
    root = Path(root).resolve(strict=True)
    if examples is not None:
        examples = Path(examples).resolve(strict=True)
    output = external_output(output, root, *([examples] if examples is not None else []))
    check(
        not (integrity_only and examples is not None),
        "Integrity-only mode cannot be combined with replay options",
    )
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "release": None,
        "pcda_mosaic": __version__,
        "scope": "release",
        "mode": "integrity" if integrity_only else "complete",
        "status": "FAIL",
    }
    try:
        print("Checking all release files", flush=True)
        info = report["integrity"] = audit(root)
        report["release"] = info.get("release")
        check(report["release"] == SPADES, "Unknown dataset version")
        check(
            info["release_integrity"] == "PASS" and info["document_changes"] == {},
            "SPADES integrity check failed",
        )
        if not integrity_only:
            if examples is not None:
                from . import templates

                print("Comparing PCDA MOSAIC wet templates with saved system XML", flush=True)
                report["templates"] = templates.verify(root, examples)
                check(report["templates"]["status"] == "PASS", "Template mismatch")
                write_json(output / "templates.json", report["templates"])
            report.update(replay(root, output))
            reference = root / "07_metadata/verification/results.json"
            compare_exact(report["replay"], read(reference), "SPADES reference")
            check(
                report["reference_exact"] is True
                and (output / "results.json").read_bytes() == reference.read_bytes(),
                "SPADES requires byte-identical results.json",
            )
        report["status"] = "PASS"
        return report
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(output / "verification.json", report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"PCDA MOSAIC {__version__}")
    parser.add_argument("root", type=Path, help="Expanded SPADES v1.0.0 dataset")
    parser.add_argument("output", type=Path, help="New folder outside the dataset")
    parser.add_argument(
        "--integrity-only",
        action="store_true",
        help="Check the full release without numerical replay",
    )
    parser.add_argument(
        "--pcda-examples",
        dest="examples",
        type=Path,
        help="Also check PCDA MOSAIC examples/pcda against wet system XML",
    )
    args = parser.parse_args(argv)
    for variable in THREAD_VARS:
        os.environ[variable] = "1"
    try:
        result = verify(**vars(args))
    except (ValueError, RuntimeError, ImportError, OSError, KeyError) as exc:
        print(f"PCDA MOSAIC verification failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"PASS {result['scope']} {result['mode']}. Release integrity {result['integrity']['release_integrity']}."
    )
    print(args.output / "verification.json")
    return 0
