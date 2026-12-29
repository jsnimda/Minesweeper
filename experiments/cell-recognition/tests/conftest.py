from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cell_recognition.dataset.generation_config import GenerationConfig, default_sampling_policy
from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy

from cell_recognition.dataset.generation_report import GenerationReport
from cell_recognition.dataset.schema import (
    EVALUATION_POLICY, GENERATOR_REVISION, SCHEMA_VERSION,
    config_fingerprint, label_contract, build_annotation,
)
from cell_recognition.labels import encode_cell_targets


def disabled_legibility_policy():
    return replace(default_sampling_policy(), legibility=LegibilityPolicy(min_flag_size=None, min_mine_size=None))


@pytest.fixture
def record_v5():
    config = GenerationConfig(sampling=disabled_legibility_policy(), train=1, val=0, test=0)
    digest = config_fingerprint(config)
    manifest = {
        "schema_version": SCHEMA_VERSION, "dataset_name": "smoke",
        "evaluation_policy": EVALUATION_POLICY, "labels": label_contract(),
        "generation_config": config.to_dict(), "config_sha256": digest,
        "provenance": {"generator_revision": GENERATOR_REVISION,
                       "renderer_revision": "renderer-1", "source_revision": "commit-id",
                       "environment": {"python": "3.13.18"}},
    }
    states = [[9] * 9 for _ in range(9)]
    states[0][:3] = [5, 10, 14]
    opened = [[False] * 9 for _ in range(9)]
    opened[0][0] = True
    edges = [index * 20 * (187 / 180) for index in range(9)] + [187.]
    board = {
        "board_id": "board-" + "a" * 64, "game_state_id": "state-" + "b" * 64,
        "status": "active", "rows": 9, "columns": 9, "x_edges": edges, "y_edges": edges.copy(),
        "cell_states": states, "opened_surfaces": opened,
        "starting_markers": [[False] * len(states[0]) for _ in states],
        "renderer": "microsoft_hd", "style": "microsoft", "theme": "default",
        "generation_mode": "normal", "boxes": {"grid": [0, 0, 187, 187]},
        "style_parameters": {
            "pitch": 20, "pitch_x": 20, "pitch_y": 20, "gap": 2, "cell_size": 18,
            "base_cell_size": 18, "cell_width": 18, "cell_height": 18, "zoom": 1.,
            "symbol_legibility": {"font": {"minimum_glyph_height": 5., "sampled_scale": .72,
                "effective_scale": .72, "multiplier": 1., "original_dimensions": [6., 9.], "native_dimensions": [6., 9.],
                "minimum_stage_dimensions": [6., 9.],
                "final_dimensions": [6. * 187 / 180, 9. * 187 / 180], "minimum_met": True, "within_safe_extent": True}},
            "font_family": "Arial", "font_scale": .72, "bold": True,
            "mine_variant": "classic", "digit_palette": ["#012345"] * 8,
        },
    }
    game = {"rows": 9, "columns": 9, "mine_count": 10, "status": "active", "progress": .8,
            "elapsed_seconds": 7, "generation_mode": "normal", "seed": 12,
            "appearance": {"style": "microsoft", "theme": "default", "cell_size": 18, "zoom": 1., "minimum_glyph_height": 5.}}
    game["gameplay_options"] = config.sampling.gameplay.options()
    scene = {"mode": "grid", "seed": 11, "layout_seed": 13,
             "windows": [{"type": "minesweeper", "content": game}]}
    factor = 187 / 180
    capture = {"resize_factor": factor, "brightness": 1., "contrast": 1., "blur": 0.,
               "jpeg_quality": None, "resampling": "lanczos"}
    sampling = {"games": [{"board": {"branch": "beginner", "rows": 9, "columns": 9, "mine_count": 10,
                                    "aspect_ratio": None, "cell_size": 18},
                           "gameplay_category": "late", "generation_mode": "normal",
                           "appearance": {"appearance_mode": "mixed"}, "minimum_glyph_height": 5., "min_flag_size": None, "min_mine_size": None}], "capture": capture}
    provenance = {"attempt_seed": f"{config.seed}:train:0:0:scene", "requested_scene": scene,
                  "fitted_scene": scene, "resolved_scene": scene | {"layout": [{"index": 0, "cell_size": 18, "content_size": [178, 178]}]},
                  "sampling": sampling, "capture_transform": capture | {"actual_scale": [factor, factor]},
                  "native_size": [178, 178], "final_pitch": [20 * factor, 20 * factor],
                  "pitch_sampling": {"requested_pitch": 20 * factor},
                  "requested_progress": .8, "realized_progress": 1/71}
    for name in ("fitted_scene", "resolved_scene"):
        provenance[name] = deepcopy(provenance[name])
        provenance[name]["windows"][0]["content"]["appearance"]["legibility_capture_scale"] = [factor, factor]
        provenance[name]["windows"][0]["content"]["appearance"]["legibility_pitch_scale"] = [factor, factor]
    annotation = build_annotation(SimpleNamespace(size=(187, 187)), {"boards": [board]}, provenance,
                                  split="train", sample_id="000000", config_sha256=digest, attempt=0)
    return json.loads(json.dumps(manifest)), json.loads(json.dumps(annotation))

@pytest.fixture
def records(record_v5):
    return deepcopy(record_v5)


@pytest.fixture
def set_targets():
    def encode(annotation):
        source = annotation["source"]
        labels = encode_cell_targets(source["cell_states"], opened_surfaces=source["opened_surfaces"])
        annotation["targets"] = {name: getattr(labels, name).tolist()
                                 for name in ("surface", "content", "surface_valid")}
    return encode


@pytest.fixture
def completed_dataset(tmp_path, records):
    """Write two deterministic schema-5 boards and a matching report."""
    manifest, first = records
    config = GenerationConfig(sampling=disabled_legibility_policy(), train=2, val=0, test=0)
    digest = config_fingerprint(config)
    manifest.update(generation_config=config.to_dict(), config_sha256=digest)
    first["config_sha256"] = digest

    rows, columns, mines = 5, 6, 6
    native_width, native_height = 118, 98
    factor = 187 / 180
    width, height = round((native_width + 2) * factor), round((native_height + 2) * factor)
    x_scale, y_scale = width / (native_width + 2), height / (native_height + 2)
    states = [[9] * columns for _ in range(rows)]
    states[0][0] = 1
    opened = [[False] * columns for _ in range(rows)]
    opened[0][0] = True
    params = deepcopy(first["source"]["rendering"]["style_parameters"])
    params["symbol_legibility"]["font"]["final_dimensions"] = [6. * x_scale, 9. * y_scale]
    board = {
        "board_id": "board-" + "c" * 64, "game_state_id": "state-" + "d" * 64,
        "status": "active", "rows": rows, "columns": columns,
        "x_edges": [index * 20 * x_scale for index in range(columns)] + [float(width)],
        "y_edges": [index * 20 * y_scale for index in range(rows)] + [float(height)],
        "cell_states": states, "opened_surfaces": opened,
        "starting_markers": [[False] * len(states[0]) for _ in states],
        "renderer": "microsoft_hd", "style": "microsoft", "theme": "default",
        "generation_mode": "normal", "style_parameters": params,
        "boxes": {"grid": [0, 0, width, height]},
    }
    game = {"rows": rows, "columns": columns, "mine_count": mines, "status": "active",
            "progress": .8, "elapsed_seconds": 7, "generation_mode": "normal", "seed": 22,
            "appearance": {"style": "microsoft", "theme": "default", "cell_size": 18, "zoom": 1., "minimum_glyph_height": 5.}}
    game["gameplay_options"] = config.sampling.gameplay.options()
    scene = {"mode": "grid", "seed": 21, "layout_seed": 23,
             "windows": [{"type": "minesweeper", "content": game}]}
    capture = {"resize_factor": factor, "brightness": 1., "contrast": 1., "blur": 0.,
               "jpeg_quality": None, "resampling": "lanczos"}
    sampling = {"games": [{"board": {"branch": "variable", "rows": rows, "columns": columns,
                                    "mine_count": mines, "aspect_ratio": 1.2,
                                    "cell_size": 18},
                           "gameplay_category": "late", "generation_mode": "normal",
                           "appearance": {"appearance_mode": "mixed"}, "minimum_glyph_height": 5., "min_flag_size": None, "min_mine_size": None}], "capture": capture}
    provenance = {"attempt_seed": f"{config.seed}:train:1:0:scene",
                  "requested_scene": scene, "fitted_scene": scene,
                  "resolved_scene": scene | {"layout": [{"index": 0, "cell_size": 18,
                                                         "content_size": [native_width, native_height]}]},
                  "sampling": sampling, "capture_transform": capture | {"actual_scale": [x_scale, y_scale]},
                  "native_size": [native_width, native_height], "final_pitch": [20 * x_scale, 20 * y_scale],
                  "pitch_sampling": {"requested_pitch": 20 * factor},
                  "requested_progress": .8, "realized_progress": 1 / (rows * columns - mines)}
    for name in ("fitted_scene", "resolved_scene"):
        provenance[name] = deepcopy(provenance[name])
        provenance[name]["windows"][0]["content"]["appearance"]["legibility_capture_scale"] = [x_scale, y_scale]
        provenance[name]["windows"][0]["content"]["appearance"]["legibility_pitch_scale"] = [x_scale, y_scale]
    second = build_annotation(SimpleNamespace(size=(width, height)), {"boards": [board]}, provenance,
                              split="train", sample_id="000001", config_sha256=digest, attempt=0)

    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()
    (tmp_path / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
    images = {}
    for annotation in (second, first):
        sample_id = annotation["sample_id"]
        sample = tmp_path / "train" / sample_id
        sample.mkdir()
        image_width, image_height = annotation["source"]["image_size"]
        pixels = np.arange(image_width * image_height * 3, dtype=np.uint32)
        rgb = ((pixels * 7 + int(sample_id)) % 256).astype(np.uint8).reshape(image_height, image_width, 3)
        Image.fromarray(rgb).save(sample / "image.png", format="PNG")
        (sample / "annotation.json").write_text(json.dumps(annotation), encoding="utf-8")
        images[sample_id] = rgb

    report = GenerationReport(config, manifest["dataset_name"], GENERATOR_REVISION, digest)
    for annotation in (first, second):
        report.record("train", 1, {})
        report.accept("train", annotation)
    sidecar = report.summary("complete")
    sidecar["totals"].update(duration_seconds=0., boards_per_second=0.)
    (tmp_path / "generation_report.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return tmp_path, manifest, first, images
