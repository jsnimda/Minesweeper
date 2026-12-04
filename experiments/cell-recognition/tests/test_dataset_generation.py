from dataclasses import replace
import json

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("synthetic_scenes", reason="install the development dependencies with uv sync")

from cell_recognition.dataset import generator
from cell_recognition.dataset.sampler import RejectedAttempt, plan_render, sample_request
from cell_recognition.dataset.sampling_config import STATUSES, STYLES, SamplingConfig, SourceLimits
from cell_recognition.dataset.schema import config_fingerprint, validate_annotation, validate_manifest
from cell_recognition.labels import encode_cell_targets


def _fixed_config(*, style="classic", status="new", **overrides):
    settings = {
        "train": 1, "val": 0, "test": 0,
        "board_weights": dict(beginner=1, intermediate=0, expert=0,
                              random_small=0, random_medium=0, random_large=0),
        "appearance": {"board_style_weights": {style: 1}, "colors_enabled": False,
                       "region_background_enabled": False, "region_padding_enabled": False,
                       "microsoft_gap_variation_probability": 0., "rounded_gap_variation_probability": 0.},
        "status_weights": {name: int(name == status) for name in STATUSES},
        "pitch_bins": ((10, 10, 1),),
        "targeted_fraction": 0,
        "question_mark_probability": dict(active=0, lost=0),
        "max_attempts_per_sample": 3,
    }
    return SamplingConfig(**(settings | overrides))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_sampling_is_seeded_key_order_independent_and_configuration_driven(font_faces):
    config = _fixed_config(style="windows7", status="active", targeted_fraction=1,
                           target_weights=dict(number_5=0, number_6=0, number_7=0, number_8=1),
                           question_mark_probability=dict(active=1, lost=0),
                           question_mark_count_range=(2, 2))
    reordered = SamplingConfig.from_dict(json.loads(json.dumps(config.to_dict(), sort_keys=True)))
    first = sample_request(config, "train", 0, 0, faces=font_faces)
    assert first == sample_request(reordered, "train", 0, 0, faces=font_faces)
    assert (first.rows, first.columns, first.requested_pitch) == (9, 9, 10)
    assert (first.style, first.status, first.target_category, first.requested_question_marks) == (
        "windows7", "active", "number_8", 2,
    )
    retry = sample_request(config, "train", 0, 1, faces=font_faces)
    assert retry.sample_seed == first.sample_seed and retry.game_seed != first.game_seed
    assert sample_request(config, "val", 0, 0, faces=font_faces).sample_seed != first.sample_seed
    assert sample_request(replace(config, seed=43), "train", 0, 0, faces=font_faces) != first


@pytest.mark.parametrize("status", STATUSES)
@pytest.mark.parametrize("style", STYLES)
def test_shared_renderer_produces_complete_board_and_exact_labels(style, status, prepared_fonts):
    config = _fixed_config(style=style, status=status, pitch_bins=((10, 11, 1),))
    request = replace(sample_request(config, "train", 0, 0), game_seed=42, mine_count=10,
                      requested_pitch=10, elapsed_seconds=0 if status == "new" else 17,
                      requested_progress={"new": 0., "active": .4, "won": 1., "lost": .4}[status],
                      progress_category="middle" if status == "active" else None)
    plan = plan_render(request, config)
    image, board = generator._render_board(request, plan)
    annotation = generator._annotation(request, board, plan, "train", "000000", config_fingerprint(config))
    validate_annotation(annotation)
    source = annotation["source"]
    encoded = encode_cell_targets(source["cell_states"], opened_surfaces=source["opened_surfaces"])
    assert image.mode == "RGB" and image.size == plan.native_size
    assert source["status"] == status and source["rendering"]["style"] == style
    assert encoded.visible.shape == (9, 9)
    assert source["x_edges"][0] == source["y_edges"][0] == 0
    assert source["x_edges"][-1] == plan.final_size[0] and source["y_edges"][-1] == plan.final_size[1]
    assert annotation["targets"]["surface"] == encoded.surface.tolist()
    assert annotation["targets"]["content"] == encoded.content.tolist()
    assert annotation["targets"]["surface_valid"] == encoded.surface_valid.tolist()
    provenance = annotation["provenance"]
    assert provenance["mine_count"] == 10
    assert provenance["elapsed_seconds"] == request.elapsed_seconds
    assert provenance["revealed_count"] == np.count_nonzero(encoded.visible <= 8)
    assert provenance["flag_count"] == np.count_nonzero(np.isin(encoded.visible, [10, 13]))
    if status == "lost":
        assert np.count_nonzero(encoded.visible == 12) == 1


def test_scaled_microsoft_gaps_and_rectangular_raster_preserve_fractional_edges(prepared_fonts):
    config = _fixed_config(style="microsoft", pitch_bins=((6, 11, 1),))
    request = replace(sample_request(config, "train", 0, 0), rows=16, columns=30,
                      requested_pitch=7, game_seed=42)
    plan = plan_render(request, config)
    assert plan.cell_size == 8
    assert plan.native_size == (269, 143)
    assert plan.final_size == (209, 111)
    assert plan.final_pitch == (9 * (209 / 269), 9 * (111 / 143))
    _, board = generator._render_board(request, plan)
    annotation = generator._annotation(request, board, plan, "train", "000000", config_fingerprint(config))
    source = annotation["source"]
    assert source["x_edges"][1] == pytest.approx(8.5 * 209 / 269)
    assert source["y_edges"][1] == pytest.approx(8.5 * 111 / 143)
    assert source["x_edges"][-1] == 209 and source["y_edges"][-1] == 111
    validate_annotation(annotation)


def test_infeasible_target_and_pitch_reject_in_preflight(font_faces):
    config = _fixed_config(style="microsoft", pitch_bins=((7, 7, 1),))
    request = sample_request(config, "train", 0, 0, faces=font_faces)
    # 9 tiles with unit gaps have a width of 80. Their scaled width of 62
    # is inside the area budget but the resulting pitch is below 7 pixels.
    with pytest.raises(RejectedAttempt) as error:
        plan_render(request, config)
    assert error.value.reason == "final_pitch_bin"
    with pytest.raises(RejectedAttempt) as error:
        plan_render(replace(request, status="active", target_category="number_8", mine_count=7), config)
    assert error.value.reason == "target_infeasible"


def test_target_markers_and_shared_appearance_use_shared_renderer(prepared_fonts):
    config = _fixed_config(style="google", status="active", targeted_fraction=1,
                           question_mark_probability=dict(active=1, lost=0))
    request = replace(sample_request(config, "train", 0, 0), game_seed=42, mine_count=10,
                      target_category="number_8", requested_question_marks=2,
                      progress_category="middle", requested_progress=.4)
    plan = plan_render(request, config)
    _, board = generator._render_board(request, plan)
    annotation = generator._annotation(request, board, plan, "train", "000000", config_fingerprint(config))
    provenance = annotation["provenance"]
    cells = np.asarray(annotation["source"]["cell_states"])
    opened = np.asarray(annotation["source"]["opened_surfaces"])
    assert provenance["target_observed"] is True and cells[tuple(provenance["target_position"])] == 8
    assert provenance["requested_question_marks"] == provenance["visible_question_marks"] == 2
    assert not opened[cells == 14].any()
    params = annotation["source"]["rendering"]["style_parameters"]
    assert 0 <= params["boundary_ratio"] <= .25
    assert .60 <= params["font_scale"] <= .80
    validate_annotation(annotation)


def test_marker_count_can_fail_after_canvas_preflight(prepared_fonts):
    config = _fixed_config(status="lost")
    request = replace(sample_request(config, "train", 0, 0), game_seed=42, mine_count=10,
                      requested_progress=.4, requested_question_marks=71)
    plan = plan_render(request, config)
    with pytest.raises(RejectedAttempt) as error:
        generator._render_board(request, plan)
    assert error.value.reason == "question_marks_infeasible"


def test_successful_export_resizes_once_and_writes_lossless_rgb(tmp_path):
    config = _fixed_config(train=2, val=1, test=1, pitch_bins=((6, 6, 1),))
    root = tmp_path / "tiny"
    report = generator.generate_dataset(root, config)
    manifest = _json(root / "dataset.json")
    assert config_fingerprint(validate_manifest(manifest)) == config_fingerprint(config)
    assert _json(root / generator.REPORT_NAME) == report
    assert report["status"] == "complete" and not (root / generator.INCOMPLETE_MARKER).exists()
    assert report["totals"]["requested_boards"] == report["totals"]["exported_boards"] == 4
    boards_by_split = {}
    for split, count in (("train", 2), ("val", 1), ("test", 1)):
        assert sorted(path.name for path in (root / split).iterdir()) == [f"{i:06d}" for i in range(count)]
        boards_by_split[split] = set()
        for index in range(count):
            sample = root / split / f"{index:06d}"
            annotation = _json(sample / "annotation.json")
            validate_annotation(annotation, manifest=manifest)
            boards_by_split[split].add(annotation["source"]["board_id"])
            with Image.open(sample / "image.png") as rgb:
                assert rgb.format == "PNG" and rgb.mode == "RGB" and rgb.size == (54, 54)
                if split == "train" and index == 0:
                    request = sample_request(config, split, index, 0)
                    plan = plan_render(request, config)
                    native, _ = generator._render_board(request, plan)
                    expected = native.resize(plan.final_size, Image.Resampling.LANCZOS)
                    assert rgb.tobytes() == expected.tobytes()
        counts = report["splits"][split]
        assert counts["requested_boards"] == counts["exported_boards"] == count
        assert counts["cell_counts"]["visible"]["hidden"] == counts["cell_counts"]["surface_valid"] == 81 * count
        assert counts["cell_counts"]["content"]["none"] == 81 * count
        assert counts["board_distributions"]["accepted"]["realized_pitch_bin"] == {"0": count}
    assert len(set.union(*boards_by_split.values())) == sum(map(len, boards_by_split.values()))
    assert report["identities"]["cross_split_isolated"]
    with pytest.raises(FileExistsError):
        generator.generate_dataset(root, config)


def test_repeated_exports_reproduce_source_image_and_annotation(tmp_path):
    config = _fixed_config(status="active")
    first, second = tmp_path / "first", tmp_path / "second"
    assert generator.generate_dataset(first, config) == generator.generate_dataset(second, config)
    for name in ("annotation.json", "image.png"):
        relative = f"train/000000/{name}"
        assert (first / relative).read_bytes() == (second / relative).read_bytes()


def test_resource_rejection_is_bounded_and_preserves_failure_report(tmp_path, monkeypatch):
    def unexpected_render(*args, **kwargs):
        pytest.fail("budget rejection must precede rendering")

    monkeypatch.setattr(generator, "render_scene", unexpected_render)
    config = _fixed_config(limits=SourceLimits(max_width=89))
    root = tmp_path / "over-budget"
    with pytest.raises(generator.GenerationExhaustedError, match="train/000000 exhausted 3 attempts"):
        generator.generate_dataset(root, config)
    assert (root / generator.INCOMPLETE_MARKER).exists()
    assert not (root / "dataset.json").exists()
    report = _json(root / generator.REPORT_NAME)
    assert report["status"] == "failed"
    assert report["failure"]["last_request"]["requested_pitch"] == 10
    train = report["splits"]["train"]
    assert train["attempts"] == train["rejections"] == 3
    assert train["rejection_reasons"] == {"native_budget": 3}
    assert train["board_distributions"]["rejected"]["dimensions"] == {"9x9": 3}
    assert train["exported_boards"] == 0 and not list((root / "train").iterdir())


def test_same_split_duplicates_are_reported_and_cross_split_collision_retries(tmp_path, monkeypatch):
    render = generator._render_board
    requests = []

    def inject_duplicate(request, plan):
        image, board = render(request, plan)
        requests.append(request)
        if len(requests) <= 3:
            board = dict(board, board_id="board-" + "a" * 64, game_state_id="state-" + "b" * 64)
        return image, board

    monkeypatch.setattr(generator, "_render_board", inject_duplicate)
    config = _fixed_config(train=2, val=1)
    report = generator.generate_dataset(tmp_path / "collision", config)
    ids = report["identities"]
    assert ids["unique_boards"] == ids["unique_game_states"] == 2
    assert ids["accepted_duplicate_boards"] == ids["accepted_duplicate_game_states"] == 1
    assert ids["rejected_cross_split_boards"] == 1
    assert report["splits"]["val"]["attempts"] == 2
    assert requests[2] == sample_request(config, "val", 0, 0)
    assert requests[3] == sample_request(config, "val", 0, 1)


def test_unexpected_error_after_sample_keeps_export_incomplete(tmp_path, monkeypatch):
    render = generator._render_board
    root = tmp_path / "partial"

    def fail_after_one(request, plan):
        if (root / "train" / "000000").exists():
            raise RuntimeError("unexpected renderer failure")
        return render(request, plan)

    monkeypatch.setattr(generator, "_render_board", fail_after_one)
    with pytest.raises(RuntimeError, match="unexpected renderer failure"):
        generator.generate_dataset(root, _fixed_config(train=2))
    assert (root / generator.INCOMPLETE_MARKER).exists()
    assert not (root / "dataset.json").exists()
    assert (root / "train" / "000000" / "image.png").exists()
    report = _json(root / generator.REPORT_NAME)
    assert report["status"] == "failed"
    assert report["splits"]["train"]["exported_boards"] == 1
    assert report["splits"]["train"]["attempts"] == 2
    assert report["failure"]["sample_id"] == "000001"
