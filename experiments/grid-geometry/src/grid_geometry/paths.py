"""Shared notebook path helpers."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"
RUNS_DIR = PROJECT_ROOT / "runs"
EVALUATIONS_DIR = PROJECT_ROOT / "evaluations"


def project_directory(cwd):
    """Find the project when invoked from its root or notebook directory."""
    project = Path(cwd).resolve()
    if project.name == "notebooks":
        project = project.parent
    if not (project / "src" / "grid_geometry").is_dir():
        raise RuntimeError("Open the notebook from the grid-geometry project root or notebooks directory")
    return project


def _directory_name(name, label):
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError(f"Use a single {label} directory name: {name!r}")
