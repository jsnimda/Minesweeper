"""Lazy loading and extraction for complete-board RGB datasets."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..extraction import CellExtraction, ExtractionMethod, extract_cells
from .constants import SPLITS
from .schema import INCOMPLETE_MARKER, validate_annotation, validate_manifest


@dataclass(frozen=True)
class BoardMetadata:
    """Validated schema annotation and NumPy geometry and supervision arrays."""

    annotation: dict
    x_edges: NDArray[np.float64]
    y_edges: NDArray[np.float64]
    visible: NDArray[np.int8]
    surface: NDArray[np.int8]
    content: NDArray[np.int8]
    surface_valid: NDArray[np.bool_]

    @property
    def sample_id(self) -> str:
        return self.annotation["sample_id"]

    @property
    def split(self) -> str:
        return self.annotation["split"]

    @property
    def board_id(self) -> str:
        return self.annotation["source"]["board_id"]

    @property
    def game_state_id(self) -> str:
        return self.annotation["source"]["game_state_id"]

    @property
    def rows(self) -> int:
        return self.visible.shape[0]

    @property
    def columns(self) -> int:
        return self.visible.shape[1]

    @property
    def starting_markers(self) -> NDArray[np.bool_]:
        """Visual overlay mask. Historical exports had no starting markers."""
        mask = self.annotation["source"].get("starting_markers")
        return np.zeros_like(self.visible, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

    @property
    def rendering(self) -> dict:
        return self.annotation["source"]["rendering"]

    @property
    def provenance(self) -> dict:
        return self.annotation["provenance"]


@dataclass(frozen=True)
class BoardSample:
    """Original RGB raster and validated metadata for one observation."""

    image: NDArray[np.uint8]
    metadata: BoardMetadata

    def extract(self, *, output_height: int = 32, output_width: int = 32,
                extraction_method: ExtractionMethod = "fractional",
                allow_invalid: bool = False) -> "ExtractedBoard":
        """Sample the original image at the requested resolution every time."""
        metadata = self.metadata
        extraction = extract_cells(
            self.image, metadata.x_edges, metadata.y_edges,
            output_height=output_height, output_width=output_width,
            extraction_method=extraction_method,
        )
        if not allow_invalid and not extraction.valid.all():
            invalid = int(extraction.valid.size - np.count_nonzero(extraction.valid))
            raise InvalidBoardExtraction(metadata, extraction.valid.size, invalid)
        return ExtractedBoard(extraction, metadata)


class InvalidBoardExtraction(ValueError):
    """A complete board has unexpected missing image evidence."""

    def __init__(self, metadata: BoardMetadata, cell_count: int, invalid_count: int):
        self.valid_count = cell_count - invalid_count
        self.invalid_count = invalid_count
        super().__init__(
            f"{metadata.split}/{metadata.sample_id}: complete board has {invalid_count} invalid extraction slots"
        )


@dataclass(frozen=True)
class FlatCells:
    """Row-major cell views with zero-based coordinates on the source board."""

    images: NDArray[np.uint8]
    visible: NDArray[np.int8]
    surface: NDArray[np.int8]
    content: NDArray[np.int8]
    surface_valid: NDArray[np.bool_]
    extraction_valid: NDArray[np.bool_]
    source_rectangles: NDArray[np.float64]
    row_indices: NDArray[np.intp]
    column_indices: NDArray[np.intp]
    metadata: BoardMetadata


@dataclass(frozen=True)
class ExtractedBoard:
    """Lattice-shaped cells and targets, without retaining the source raster."""

    extraction: CellExtraction
    metadata: BoardMetadata

    def flatten(self) -> FlatCells:
        """Flatten only the board axes, keeping image and target arrays as views."""
        cells = self.extraction
        metadata = self.metadata
        return FlatCells(
            images=cells.images.reshape(-1, cells.output_height, cells.output_width, 3),
            visible=metadata.visible.reshape(-1),
            surface=metadata.surface.reshape(-1),
            content=metadata.content.reshape(-1),
            surface_valid=metadata.surface_valid.reshape(-1),
            extraction_valid=cells.valid.reshape(-1),
            source_rectangles=cells.source_rectangles.reshape(-1, 4),
            row_indices=np.repeat(np.arange(cells.rows, dtype=np.intp), cells.columns),
            column_indices=np.tile(np.arange(cells.columns, dtype=np.intp), cells.rows),
            metadata=metadata,
        )


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def _read_rgb_png(path: Path, expected_size: tuple[int, int]) -> NDArray[np.uint8]:
    try:
        with path.open("rb") as stream:
            # Pillow exposes 16-bit truecolor PNGs as RGB too. Check the
            # IHDR bit depth and color type before Pillow can reduce them.
            header = stream.read(26)
            if (header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
                    or header[24:26] != b"\x08\x02"):
                raise ValueError(f"Expected an 8-bit RGB PNG at {path}")
            stream.seek(0)
            with Image.open(stream, formats=("PNG",)) as image:
                if (image.mode != "RGB" or getattr(image, "n_frames", 1) != 1
                        or "transparency" in image.info):
                    raise ValueError(f"Expected a single opaque RGB PNG at {path}")
                if image.size != expected_size:
                    raise ValueError(f"{path}: image dimensions {image.size} do not match {expected_size}")
                return np.asarray(image)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Could not decode RGB PNG at {path}: {exc}") from exc


class BoardDataset:
    """A completed dataset split with indexed, lazy board access.

    Opening reads the manifest and checks the selected directory inventory.
    Each access validates its annotation and decodes its PNG. Instances keep
    paths and manifest metadata in memory, with no board or cell cache.
    """

    def __init__(self, root: str | Path, split: str):
        if split not in SPLITS:
            raise ValueError(f"Unsupported split {split!r}. Expected train, val or test.")
        self.root, self.manifest, self.config = _open_dataset(root)
        self.split = split
        self._directory = self.root / split
        self.sample_ids, issues = _split_inventory(self._directory, getattr(self.config, split))
        if issues:
            raise issues[0][2]

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __iter__(self) -> Iterator[BoardSample]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int) -> BoardSample:
        metadata = self.load_metadata(index)
        return _load_board(self._directory / metadata.sample_id, metadata)

    def load_metadata(self, index: int) -> BoardMetadata:
        """Read and validate one indexed annotation without decoding its PNG."""
        sample_id = self.sample_ids[index]
        directory = self._directory / sample_id
        return _load_metadata(directory, sample_id, self.split, self.manifest)


def _open_dataset(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing dataset root directory: {root}")
    if (root / INCOMPLETE_MARKER).exists():
        raise ValueError(f"Dataset is incomplete: {root / INCOMPLETE_MARKER}")
    manifest_path = root / "dataset.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing dataset manifest: {manifest_path}")
    manifest = _read_json(manifest_path)
    try:
        config = validate_manifest(manifest)
    except ValueError as exc:
        raise ValueError(f"Invalid dataset manifest {manifest_path}: {exc}") from exc
    return root, manifest, config


def _split_inventory(directory, count):
    if not directory.is_dir():
        return (), [(None, None, FileNotFoundError(f"Missing dataset split directory: {directory}"))]
    actual = {path.name for path in directory.iterdir() if path.is_dir()}
    indices = set()
    extra = []
    for name in actual:
        if name.isascii() and name.isdecimal():
            index = int(name)
            if index < count and f"{index:06d}" == name:
                indices.add(index)
                continue
        extra.append(name)
    issues = []
    if len(indices) != count or extra:
        missing = list(islice((f"{index:06d}" for index in range(count) if index not in indices), 3))
        issue = ValueError(
            f"{directory}: expected {count} sample directories, found {len(actual)} "
            f"(missing {missing}, unexpected {sorted(extra)[:3]})"
        )
        issues.append((None, None, issue))
    present = tuple(f"{index:06d}" for index in sorted(indices))
    for sample_id in present:
        for filename in ("annotation.json", "image.png"):
            path = directory / sample_id / filename
            if not path.is_file():
                issues.append((sample_id, filename, FileNotFoundError(f"Missing required sample file: {path}")))
    return present, issues


def _load_metadata(directory, sample_id, split, manifest):
    annotation_path = directory / "annotation.json"
    annotation = _read_json(annotation_path)
    try:
        validate_annotation(annotation, manifest=manifest)
    except ValueError as exc:
        raise ValueError(f"Invalid sample annotation {annotation_path}: {exc}") from exc
    if annotation["sample_id"] != sample_id or annotation["split"] != split:
        raise ValueError(f"{annotation_path}: annotation identity does not match its directory")

    source, targets = annotation["source"], annotation["targets"]
    return BoardMetadata(
        annotation=annotation,
        x_edges=np.asarray(source["x_edges"], dtype=np.float64),
        y_edges=np.asarray(source["y_edges"], dtype=np.float64),
        visible=np.asarray(source["cell_states"], dtype=np.int8),
        surface=np.asarray(targets["surface"], dtype=np.int8),
        content=np.asarray(targets["content"], dtype=np.int8),
        surface_valid=np.asarray(targets["surface_valid"], dtype=bool),
    )


def _load_board(directory, metadata):
    expected_size = tuple(metadata.annotation["source"]["image_size"])
    return BoardSample(_read_rgb_png(directory / "image.png", expected_size), metadata)
