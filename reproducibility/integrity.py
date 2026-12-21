"""Read-only integrity and provenance checks for SPADES."""

import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from .paths import external_output

SPADES = "1.0.0"
MANIFEST = "07_metadata/checksums/files.tsv"
SEAL = "07_metadata/checksums/SHA256SUMS"
PROVENANCE = "07_metadata/provenance"
SPADES_SHA = "99637dbd2dbd83b0e70642d6aa943e2781a86c5794ecef92e1ba5c839d4695c8"
PAYLOAD_COUNT = 4903
CORE_CATALOG_SHA = "864cde6a7bb2fa62341d0f56795ba3ef88cc4a8b2206e5098e060b1969fcc5ac"
RC1_SHA = "d6aca9bf7c531901cd7f51f71c0c0a5f5cd2437eca16d73917d4ef970991769c"


def check(value, message):
    if not value:
        raise ValueError(message)


def compare_exact(observed, expected, field):
    """Name the first differing JSON value, preserving exact comparisons."""
    if observed == expected:
        return
    if isinstance(expected, dict) and isinstance(observed, dict):
        keys = expected.keys() ^ observed.keys()
        check(not keys, f"{field} differs in keys {sorted(keys)[:8]}")
        for key in expected:
            compare_exact(observed[key], expected[key], f"{field}.{key}")
    elif isinstance(expected, list) and isinstance(observed, list):
        check(len(observed) == len(expected), f"{field} differs in length")
        for i, (value, target) in enumerate(zip(observed, expected)):
            compare_exact(value, target, f"{field}[{i}]")
    else:
        raise ValueError(f"{field} expected {expected!r}, observed {observed!r}")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path, sep=","):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter=sep))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def safe_name(name):
    path = Path(name)
    check(
        path.parts
        and path.as_posix() == name
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in name,
        f"Unsafe path {name}",
    )
    return path


def _raise(error):
    raise error


def inventory(root):
    """Fail on inaccessible directories, links, special files and unexpected files."""
    files = {}
    for base, dirs, names in os.walk(root, onerror=_raise):
        for name in dirs + names:
            path = Path(base) / name
            check(not path.is_symlink(), f"Unexpected link {name}")
            if path.is_dir():
                continue
            check(path.is_file(), f"Not a regular file {name}")
            rel = path.relative_to(root).as_posix()
            if name != ".DS_Store" and rel not in (MANIFEST, SEAL):
                files[rel] = path
    return files


def inspect_files(files, expected):
    check(
        set(files) == set(expected),
        "Payload inventory differs: " + repr(sorted(files.keys() ^ expected.keys())[:8]),
    )
    size = 0
    for name, row in expected.items():
        path = files[name]
        length = path.stat().st_size
        check(
            length == int(row["bytes"]) and sha(path) == row["sha256"],
            f"Unexpected file change {name}",
        )
        size += length
    return size


def source_rows(root):
    """Read the deposited source map using its original destination column."""
    check((root / "VERSION").read_text().strip() == SPADES, "Unknown dataset version")
    source = rows(root / PROVENANCE / "source-to-spades.csv")
    check(source and all(r.get("spades_path") for r in source), "Missing spades_path")
    return source


def verify_sources(root, expected):
    """Reconcile expanded files with the original RC1 delivery and the source map."""
    prov = root / PROVENANCE
    rc1 = prov / "rc1/RELEASE-MANIFEST.tsv"
    check(sha(rc1) == RC1_SHA, "RC1 manifest")
    original = {r["path"]: r for r in rows(rc1, "\t")}
    check(len(original) == 4621, "RC1 inventory")
    source = source_rows(root)
    check(
        Counter(r["source"] for r in source)
        == {
            "rc1-full": 4606,
            "rc1-core": 201,
            "rc1-wet-archive": 40,
            "accessibility-source": 17,
        },
        "Source categories",
    )
    check(
        len({r["spades_path"] for r in source}) == len(source)
        and len({(r["source"], r["source_path"]) for r in source}) == len(source),
        "Duplicate mapping",
    )
    core = {r["source_path"]: r for r in source if r["source"] == "rc1-core"}
    check(
        core["RIGHTS.md"]["spades_path"] == PROVENANCE + "/rc1/core/RIGHTS.md",
        "Historical rights location",
    )
    catalog = prov / "catalog/release-files.csv"
    check(sha(catalog) == CORE_CATALOG_SHA, "Original compact catalog digest")
    original_core = {r["path"]: (r["bytes"], r["sha256"]) for r in rows(catalog)}
    check(
        len(original_core) == 200
        and original_core == {
            name: (r["bytes"], r["sha256"])
            for name, r in core.items() if name != "catalog/release-files.csv"
        },
        "Compact source identities",
    )
    registered = set()
    for row in source:
        name, old = row["spades_path"], row["source_path"]
        check(all(row[k] == expected[name][k] for k in ("bytes", "sha256")), name)
        if row["source"] == "rc1-full" and old not in (
            "RELEASE-MANIFEST.tsv",
            "RELEASE-MANIFEST.sha256",
        ):
            check(all(original[old][k] == row[k] for k in ("bytes", "sha256")), old)
            registered.add(old)
    containers = {
        s
        for s in original
        if s.startswith("distribution/")
        or (s.startswith("supplemental-local/wet/") and s.endswith(".zip"))
        or s == "supplemental-local/drying-index.zip"
    }
    check(set(original) - registered == containers and len(containers) == 17, "RC1 packaging")
    return {row["spades_path"] for row in source}


def audit(root):
    files = inventory(root)
    manifest = root / MANIFEST
    digest = sha(manifest)
    check(
        digest == SPADES_SHA
        and (root / SEAL).read_bytes() == f"{digest}  {MANIFEST}\n".encode("ascii"),
        "Wrong release manifest or seal",
    )
    check((root / "VERSION").read_text().strip() == SPADES, "Unknown dataset version")
    records = rows(manifest, "\t")
    expected = {r["path"]: r for r in records}
    check(len(records) == len(expected) == PAYLOAD_COUNT, "Payload count")
    size = inspect_files(files, expected)
    source_names = verify_sources(root, expected)
    return {
        "release": SPADES,
        "release_integrity": "PASS",
        "manifest_sha256": digest,
        "payload_files": len(expected),
        "matching_payloads": len(expected),
        "document_changes": {},
        "source_mappings": len(source_names),
        "verified_source_files": len(source_names),
        "actual_bytes": size + manifest.stat().st_size + (root / SEAL).stat().st_size,
    }


def core_view(root, target):
    """Recreate legacy input names for data readers in a disposable directory."""
    members = [
        r for r in source_rows(root) if r["source"] == "rc1-core"
    ]
    check(len(members) == 201, "Compact layout size")
    target = external_output(target, root)
    target.mkdir()
    for row in members:
        src = root / safe_name(row["spades_path"])
        check(src.resolve() == src and src.is_file(), "Invalid compact member")
        path = target / safe_name(row["source_path"])
        # The catalog covers every historical member. Only data are needed in
        # this transient view. Never stage dataset programs or editorial text.
        if path.suffix in {".md", ".py"}:
            continue
        path.parent.mkdir(exist_ok=True, parents=True)
        with src.open("rb") as source, path.open("xb") as out:
            shutil.copyfileobj(source, out)
        check(
            path.stat().st_size == int(row["bytes"]) and sha(path) == row["sha256"],
            row["source_path"],
        )
    catalog = {
        r["path"]: (r["bytes"], r["sha256"]) for r in rows(target / "catalog/release-files.csv")
    }
    check(
        len(catalog) == 200
        and catalog
        == {
            r["source_path"]: (r["bytes"], r["sha256"])
            for r in members
            if r["source_path"] != "catalog/release-files.csv"
        },
        "Core catalog",
    )
    return target
