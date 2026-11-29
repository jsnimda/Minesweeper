import pytest

from cell_recognition.dataset.sampling_config import preset
from cell_recognition.dataset.schema import EVALUATION_POLICY, SCHEMA_VERSION, config_fingerprint, label_contract
from cell_recognition.labels import encode_cell_targets


@pytest.fixture
def records(set_targets):
    config = preset("smoke")
    digest = config_fingerprint(config)
    manifest = {
        "schema_version": SCHEMA_VERSION,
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
        "schema_version": SCHEMA_VERSION,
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
            "appearance_policy": "moderate", "progress_category": "middle",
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
