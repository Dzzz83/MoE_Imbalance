"""Resolve the original flat recipe names for existing CLI commands."""

from pathlib import Path


def config_path(value):
    path = Path(value)
    if path.exists() or path.parent.resolve() != Path("configs").resolve():
        return path
    for group in ("baseline", "reweighting", "synthesis", "experiments"):
        candidate = path.parent / group / path.name
        if candidate.is_file():
            return candidate
    return path
