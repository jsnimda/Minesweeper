from copy import deepcopy
import json

import numpy as np
from PIL import Image
import pytest

from cell_recognition.dataset.sampling_config import preset
from cell_recognition.dataset.schema import EVALUATION_POLICY, LEGACY_EXPORT_SCHEMA_VERSION, config_fingerprint, label_contract
from cell_recognition.labels import encode_cell_targets


@pytest.fixture
def records(set_targets):
    config = preset("smoke")
    digest = config_fingerprint(config)
    manifest = {
        "schema_version": LEGACY_EXPORT_SCHEMA_VERSION,
        "dataset_name": "smoke",
        "evaluation_policy": EVALUATION_POLICY,
        "labels": label_contract(),
        "sampling_config": config.to_dict(),
        "config_sha256": digest,
        "provenance": {
            "generator_revision": "generator-1", "renderer_revision": "renderer-1",
            "source_revision": "commit-id", "environment": {"python": "3.13.18"},
        },
    }
    states = [[9] * 9 for _ in range(9)]
    states[0][:3] = [5, 10, 14]
    opened = [[False] * 9 for _ in range(9)]
    opened[0][0] = True
    edges = [0] + [(index * 20 - 1) * 187 / 178 for index in range(1, 9)] + [187]
    annotation = {
        "schema_version": LEGACY_EXPORT_SCHEMA_VERSION,
        "split": "train",
        "sample_id": "000000",
        "config_sha256": digest,
        "source": {
            "board_id": "board-" + "a" * 64, "game_state_id": "state-" + "b" * 64,
            "status": "active", "rows": 9, "columns": 9, "image_size": [187, 187],
            "x_edges": edges.copy(), "y_edges": edges.copy(), "cell_states": states,
            "opened_surfaces": opened,
            "rendering": {
                "style": "microsoft", "theme": "default", "renderer": "microsoft_hd",
                "mode": "grid", "native_size": [178, 178],
                "style_parameters": {
                    "pitch": 20, "pitch_x": 20, "pitch_y": 20, "gap": 2,
                    "cell_size": 18, "base_cell_size": 18, "cell_width": 18, "cell_height": 18,
                    "zoom": 1.0, "font_family": "Arial", "font_scale": .72, "bold": True,
                    "mine_variant": "classic", "digit_palette": ["#012345"] * 8,
                },
            },
        },
        "provenance": {
            "sample_seed": 111, "game_seed": 222, "scene_seed": 333, "appearance_seed": 444,
            "board_category": "beginner", "pitch_bin": 2, "requested_pitch": 21,
            "appearance_policy": "shared", "progress_category": "middle",
            "requested_appearance": {"style": "microsoft", "theme": "default", "cell_size": 18, "zoom": 1.0},
            "requested_progress": .20, "realized_progress": 1 / 71, "mine_count": 10,
            "elapsed_seconds": 7, "generation_mode": "targeted", "target_category": "number_5",
            "target_position": [0, 0], "target_observed": True,
            "requested_question_marks": 1, "visible_question_marks": 1,
        },
    }
    set_targets(annotation)
    return manifest, annotation


@pytest.fixture
def set_targets():
    def encode(annotation):
        source = annotation["source"]
        labels = encode_cell_targets(source["cell_states"], opened_surfaces=source["opened_surfaces"])
        annotation["targets"] = {name: getattr(labels, name).tolist()
                                 for name in ("surface", "content", "surface_valid")}
    return encode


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
    (tmp_path / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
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
        (sample / "annotation.json").write_text(json.dumps(annotation), encoding="utf-8")
        images[sample_id] = rgb
    return tmp_path, manifest, first, images


@pytest.fixture
def font_faces():
    """Provide face availability for sampling-only tests."""
    from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
    return {
        family: (False, True)
        for categories in FONT_FAMILIES.values()
        for families in categories.values()
        for family in families
    }


@pytest.fixture(scope="session")
def prepared_fonts():
    """Prepare real fonts for tests that render sampled boards."""
    from synthetic_scenes.assets.fonts.google import download
    download()
