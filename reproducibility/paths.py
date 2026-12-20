"""Shared output boundary for saved-data readers."""

from pathlib import Path


def external_output(path, *inputs):
    """Resolve links and reject aliases of an input even on case-insensitive filesystems."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Choose a fresh external output outside input directories")
    result = path.resolve()
    roots = tuple(Path(p).resolve(strict=True) for p in inputs)
    for ancestor in (result, *result.parents):
        if ancestor.exists() and any(ancestor.samefile(root) for root in roots):
            raise ValueError("Choose a fresh external output outside input directories")
    return result
