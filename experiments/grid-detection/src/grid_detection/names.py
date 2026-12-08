"""Validation for artifact directory names."""
from pathlib import Path


def validate_directory_name(name, label):
    """Reject paths where a single dataset or run directory name is expected."""
    if not isinstance(name, str) or not name or name in {".", ".."} or Path(name).name != name or "\\" in name or "\0" in name:
        raise ValueError(f"Use a single {label} directory name: {name!r}")
