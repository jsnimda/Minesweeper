from copy import deepcopy
from dataclasses import replace
import json
import struct
import zlib

import numpy as np
from PIL import Image
import pytest

from cell_recognition import extract_cells
from cell_recognition.dataset import BoardDataset, loader
from cell_recognition.dataset.sampling_config import preset
from cell_recognition.dataset.schema import INCOMPLETE_MARKER, config_fingerprint


def _write_json(path, record):
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def completed_dataset(tmp_path, records, set_targets):
    manifest, first = records
    config = preset("smoke", train=2, val=0, test=0)
    digest = config_fingerprint(config)
    manifest.update(sampling_config=config.to_dict(), config_sha256=digest)
    first["config_sha256"] = digest
    first["source"]["opened_surfaces"] = None
    set_targets(first)

    second = deepcopy(first)
    second["sample_id"] = "000001"
    second["source"].update(
        board_id="board-" + "c" * 64, game_state_id="state-" + "d" * 64,
        status="new", rows=5, columns=6, image_size=[118, 98],
        x_edges=[0, 19, 39, 59, 79, 99, 118], y_edges=[0, 19, 39, 59, 79, 98],
        cell_states=[[9] * 6 for _ in range(5)], opened_surfaces=[[False] * 6 for _ in range(5)],
    )
    second["source"]["rendering"]["native_size"] = [118, 98]
    second["provenance"].update(
        board_category="random_small", requested_pitch=20, progress_category=None,
        requested_progress=0, realized_progress=0, mine_count=4, elapsed_seconds=0,
        generation_mode="normal", target_category=None, target_position=None, target_observed=None,
        requested_question_marks=0, visible_question_marks=0,
    )
    set_targets(second)

    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()
    _write_json(tmp_path / "dataset.json", manifest)
    images = {}
    # Use reverse creation order to exercise deterministic discovery.
    for annotation in (second, first):
        sample_id = annotation["sample_id"]
        sample = tmp_path / "train" / sample_id
        sample.mkdir()
        width, height = annotation["source"]["image_size"]
        samples = np.arange(width * height * 3, dtype=np.uint32)
        rgb = ((samples * 7 + int(sample_id)) % 256).astype(np.uint8).reshape(height, width, 3)
        Image.fromarray(rgb).save(sample / "image.png", format="PNG")
        _write_json(sample / "annotation.json", annotation)
        images[sample_id] = rgb
    return tmp_path, manifest, first, images


def test_opening_checks_inventory_without_loading_annotations_or_images(completed_dataset, monkeypatch):
    root, manifest, _, _ = completed_dataset
    read_json, open_image = loader._read_json, Image.open
    read_names, decoded = [], []

    def read(path):
        read_names.append(path.name)
        return read_json(path)

    def open_png(stream, **kwargs):
        decoded.append(stream.name)
        return open_image(stream, **kwargs)

    def unexpected_extract(*args, **kwargs):
        pytest.fail("loading must leave extraction to the caller")

    monkeypatch.setattr(loader, "_read_json", read)
    monkeypatch.setattr(loader.Image, "open", open_png)
    monkeypatch.setattr(loader, "extract_cells", unexpected_extract)
    dataset = BoardDataset(root, split="train")
    assert dataset.manifest == json.loads(json.dumps(manifest))
    assert dataset.config.train == len(dataset) == 2
    assert dataset.sample_ids == ("000000", "000001")
    assert read_names == ["dataset.json"] and decoded == []
    assert dataset[1].metadata.sample_id == "000001"
    assert read_names == ["dataset.json", "annotation.json"]
    assert decoded == [str((root / "train" / "000001" / "image.png").resolve())]


def test_indexing_preserves_rgb_identity_provenance_and_variable_dimensions(completed_dataset):
    root, _, first, images = completed_dataset
    dataset = BoardDataset(root, "train")
    assert [sample.metadata.sample_id for sample in dataset] == ["000000", "000001"]
    board = dataset[0]
    metadata = board.metadata
    assert metadata.annotation == first
    assert metadata.board_id == first["source"]["board_id"]
    assert metadata.game_state_id == first["source"]["game_state_id"]
    assert metadata.split == "train"
    assert metadata.provenance == first["provenance"] and metadata.rendering == first["source"]["rendering"]
    assert (metadata.rows, metadata.columns) == (9, 9)
    assert metadata.x_edges.dtype == np.float64 and metadata.x_edges[1] == 19 * 187 / 178
    assert board.image.dtype == np.uint8
    np.testing.assert_array_equal(board.image, images["000000"])
    last = dataset[-1]
    assert (last.metadata.rows, last.metadata.columns) == (5, 6)
    assert last.extract(output_height=4, output_width=7).extraction.images.shape == (5, 6, 4, 7, 3)
    with pytest.raises(IndexError):
        dataset[2]
    assert len(BoardDataset(root, "val")) == 0
    assert len(BoardDataset(root, "test")) == 0


def test_shared_extraction_and_flattening_keep_images_targets_and_indices_aligned(completed_dataset, monkeypatch):
    root, _, _, _ = completed_dataset
    board = BoardDataset(root, "train")[0]
    calls = []

    def spy(image, x_edges, y_edges, **kwargs):
        assert image is board.image
        assert x_edges is board.metadata.x_edges and y_edges is board.metadata.y_edges
        cells = extract_cells(image, x_edges, y_edges, **kwargs)
        calls.append((kwargs, cells))
        return cells

    monkeypatch.setattr(loader, "extract_cells", spy)
    default = board.extract()
    extracted = board.extract(output_height=3, output_width=7)
    assert default.extraction is calls[0][1] and extracted.extraction is calls[1][1]
    assert [options for options, _ in calls] == [
        dict(output_height=32, output_width=32), dict(output_height=3, output_width=7),
    ]
    assert default.extraction.images.shape == (9, 9, 32, 32, 3)
    cells = extracted.extraction
    assert cells.images.shape == (9, 9, 3, 7, 3)
    assert (cells.rows, cells.columns, cells.output_height, cells.output_width) == (9, 9, 3, 7)
    assert cells.source_rectangles[0, 0, 2] == board.metadata.x_edges[1]
    flat = extracted.flatten()
    assert flat.metadata is extracted.metadata is board.metadata
    assert flat.images.shape == (81, 3, 7, 3) and np.shares_memory(flat.images, cells.images)
    y, x = np.indices((9, 9))
    np.testing.assert_array_equal(flat.row_indices, y.ravel())
    np.testing.assert_array_equal(flat.column_indices, x.ravel())
    np.testing.assert_array_equal(flat.images[10], cells.images[1, 1])
    np.testing.assert_array_equal(flat.source_rectangles[10], cells.source_rectangles[1, 1])
    for name in ("visible", "surface", "content", "surface_valid"):
        grid = getattr(board.metadata, name)
        assert grid.shape == (9, 9)
        np.testing.assert_array_equal(getattr(flat, name), grid.ravel())
        assert np.shares_memory(getattr(flat, name), grid)
    assert flat.extraction_valid.all() and np.shares_memory(flat.extraction_valid, cells.valid)
    assert flat.visible[1] == 10 and flat.surface[1] == -1 and not flat.surface_valid[1]
    np.testing.assert_array_equal(flat.visible[:3], [5, 10, 14])


def test_complete_board_rejects_invalid_extraction_slots(completed_dataset):
    root, _, _, _ = completed_dataset
    board = BoardDataset(root, "train")[0]
    shifted = board.metadata.x_edges.copy()
    shifted[0] = -1
    inconsistent = replace(board, metadata=replace(board.metadata, x_edges=shifted))
    with pytest.raises(ValueError, match="train/000000: complete board has 9 invalid extraction slots"):
        inconsistent.extract(output_height=1, output_width=1)


def test_missing_manifest_and_incomplete_export_are_rejected(completed_dataset):
    root, _, _, _ = completed_dataset
    (root / INCOMPLETE_MARKER).touch()
    with pytest.raises(ValueError, match="incomplete"):
        BoardDataset(root, "train")
    (root / INCOMPLETE_MARKER).unlink()
    (root / "dataset.json").unlink()
    with pytest.raises(FileNotFoundError, match="manifest"):
        BoardDataset(root, "train")


@pytest.mark.parametrize("key, value, message", [
    ("config_sha256", "f" * 64, "config_sha256"),
    ("schema_version", 2, "unsupported dataset schema version"),
    ("schema_version", True, "schema_version"),
])
def test_invalid_manifest_rejected(completed_dataset, key, value, message):
    root, manifest, _, _ = completed_dataset
    _write_json(root / "dataset.json", manifest | {key: value})
    with pytest.raises(ValueError, match=message):
        BoardDataset(root, "train")


def test_unsupported_or_missing_split_is_rejected(completed_dataset):
    root, _, _, _ = completed_dataset
    with pytest.raises(ValueError, match="Unsupported split"):
        BoardDataset(root, "validation")
    (root / "val").rmdir()
    with pytest.raises(FileNotFoundError, match="split directory"):
        BoardDataset(root, "val")


@pytest.mark.parametrize("name", ["annotation.json", "image.png"])
def test_missing_sample_file_is_rejected_at_open(completed_dataset, name):
    root, _, _, _ = completed_dataset
    (root / "train" / "000000" / name).unlink()
    with pytest.raises(FileNotFoundError, match=f"Missing required sample file.*{name}"):
        BoardDataset(root, "train")


def test_missing_or_extra_sample_directories_are_reported(completed_dataset):
    root, _, _, _ = completed_dataset
    directory = root / "train"
    (directory / "000001").rename(directory / "1")
    with pytest.raises(ValueError, match="expected 2 sample directories, found 2.*000001.*'1'"):
        BoardDataset(root, "train")
    (directory / "1").rename(root / "spare")
    with pytest.raises(ValueError, match="expected 2 sample directories, found 1"):
        BoardDataset(root, "train")


@pytest.mark.parametrize("key, value, message", [
    ("config_sha256", "f" * 64, "does not match manifest"),
    ("sample_id", "000001", "annotation identity does not match"),
])
def test_annotation_identity_and_manifest_consistency_checked_at_access(completed_dataset, key, value, message):
    root, _, first, _ = completed_dataset
    _write_json(root / "train" / "000000" / "annotation.json", first | {key: value})
    dataset = BoardDataset(root, "train")
    assert dataset[1].metadata.sample_id == "000001"
    with pytest.raises(ValueError, match=message):
        dataset[0]


def test_mismatched_source_image_dimensions_are_rejected(completed_dataset):
    root, _, _, _ = completed_dataset
    Image.new("RGB", (3, 5)).save(root / "train" / "000000" / "image.png")
    with pytest.raises(ValueError, match="image dimensions"):
        BoardDataset(root, "train")[0]


def _rgb16_png():
    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload)))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 16, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x01\x02\x03\x04\x05\x06"))
            + chunk(b"IEND", b""))


@pytest.mark.parametrize("image_type, message", [
    ("junk", "8-bit RGB PNG"), ("jpg", "8-bit RGB PNG"), ("gray", "8-bit RGB PNG"),
    ("rgba", "8-bit RGB PNG"), ("rgb16", "8-bit RGB PNG"),
    ("truncated", "Could not decode RGB PNG"),
])
def test_malformed_and_non_rgb8_png_images_are_rejected(completed_dataset, image_type, message):
    root, _, _, _ = completed_dataset
    path = root / "train" / "000000" / "image.png"
    if image_type == "junk":
        path.write_bytes(b"not an image")
    elif image_type == "rgb16":
        path.write_bytes(_rgb16_png())
    elif image_type == "truncated":
        path.write_bytes(path.read_bytes()[:26])
    else:
        modes = {"jpg": ("RGB", "JPEG"), "gray": ("L", "PNG"), "rgba": ("RGBA", "PNG")}
        mode, image_format = modes[image_type]
        Image.new(mode, (187, 187)).save(path, format=image_format)
    dataset = BoardDataset(root, "train")
    with pytest.raises(ValueError, match=message):
        dataset[0]
