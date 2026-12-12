"""Global evaluation protocol, scoring, inference adapter and saved reports."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from grid_geometry.evaluation import global_evaluate as evaluator
from grid_geometry.models.unet import BASELINE_MODEL_ID, REPRESENTATION_ID
from grid_geometry.recognition.adaptive_search import SearchResult, SearchSettings, SourceLattice
from grid_geometry.recognition.boundary_consensus import BoundaryConsensusResult, BoundaryRectangle, BoundaryVote, SideConsensus
from grid_geometry.recognition.boundary_evidence import BoundaryLatticeEvidence
from grid_geometry.recognition.boundary_recognition import BoundaryAdaptiveResult
from grid_geometry.recognition.boundary_snap import snap_boundary
from grid_geometry.recognition.boundary_validation import BoundaryValidationResult
from grid_geometry.recognition.geometry_result import GlobalGeometry
from grid_geometry.recognition.lattice_consensus import LatticeConsensus


def _entry(sample_id="000000"):
    return {
        "sample_id": sample_id,
        "image": f"images/{sample_id}.png",
        "category": "small_complete",
        "scene_mode": "game",
        "image_size": [160, 144],
        "board_dimensions": [8, 10],
        "geometry": {
            "origin_x": 20.0,
            "origin_y": 24.0,
            "pitch_x": 12.0,
            "pitch_y": 12.0,
            "visible_box": [20.5, 24.5, 139.5, 119.5],
        },
    }


def _result(*, accepted=True, shift=0, missing_side=None):
    # The predicted periodic origin intentionally differs from the annotation
    # by whole cells. Comparing raw lattice indices would give wrong answers.
    lattice = LatticeConsensus(12.0, 12.0, 8.0, 12.0, (), (), False)
    x0, x1 = 1 + shift, 11 + shift
    y0, y1 = 1, 9
    box = (20.0 + shift * 12, 24.0, 140.0 + shift * 12, 120.0)
    physical = (box[0] + 0.5, box[1] + 0.5, box[2] - 0.5, box[3] - 0.5)
    sides = {}
    for side, position, origin in zip(evaluator.SIDES, physical, (8, 12, 8, 12)):
        if side == missing_side:
            sides[side] = SideConsensus(side, (), (), None, None, None, 1, 0)
            continue
        snapped = snap_boundary(position, origin=origin, pitch=12)
        sides[side] = SideConsensus(
            side, (BoundaryVote(0, snapped),), (snapped.lattice_index,),
            position, snapped.lattice_coordinate, 0, 0, 0,
        )
    rectangle = None if missing_side else BoundaryRectangle((x0, x1), (y0, y1), box, physical)
    reasons = (f"missing_{missing_side}_boundary",) if missing_side else ()
    consensus = BoundaryConsensusResult(sides, rectangle, reasons)
    accepted = accepted and not missing_side
    geometry = None if missing_side else GlobalGeometry(
        8 + 12 * np.arange(x0, x1 + 1), 12 + 12 * np.arange(y0, y1 + 1),
        (x0, x1), (y0, y1),
    )
    validation = BoundaryValidationResult(consensus, bool(accepted), reasons)
    return BoundaryAdaptiveResult(
        status="accepted" if accepted else "rejected",
        search=SearchResult((0, 0, 160, 144), (), "accepted", 1.0, SourceLattice(8, 12, 12, 12)),
        lattice_evidence=BoundaryLatticeEvidence((), lattice),
        validation=validation,
        candidate_geometry=geometry,
        reasons=reasons,
    )


def _record(result):
    record = evaluator.recognition_record(result, _entry())
    record["category"] = "small_complete"
    record["timing_ms"].update(image_loading=1.0, recognition=5.0, inference=2.0)
    return record


def test_perturbation_is_independent_per_side_and_repeatable():
    box = (1.0, 2.0, 101.0, 52.0)
    a, fractions = evaluator.perturb_detection_box(box, seed=42, sample_id="000001")
    assert a == pytest.approx(np.asarray(box) + np.asarray(fractions) * [100, 50, 100, 50])
    assert all(-0.1 <= value <= 0.1 for value in fractions)
    assert len(set(fractions)) == 4
    evaluator.perturb_detection_box(box, seed=42, sample_id="000002")
    assert (a, fractions) == evaluator.perturb_detection_box(box, seed=42, sample_id="000001")
    assert (a, fractions) != evaluator.perturb_detection_box(box, seed=43, sample_id="000001")
    assert (a, fractions) != evaluator.perturb_detection_box(box, seed=42, sample_id="000002")
    # No clipping, including perturbations beyond the source image.
    for seed in range(20):
        result, _ = evaluator.perturb_detection_box((0, 0, 100, 100), seed=seed, sample_id="000000")
        if result[0] < 0:
            break
    else:
        pytest.fail("expected an outward perturbation")


def test_correctness_is_index_origin_invariant_and_physical_error_is_separate():
    result = _record(_result())
    assert result["correct"] and result["accepted"]
    assert result["lattice"]["alignment_error_x"] == 0
    assert result["boundaries"]["right"]["predicted_index"] == 10
    assert result["boundaries"]["right"]["mode_indices"] == [11]
    assert result["boundaries"]["left"]["error_px"] == 0
    shifted = _record(_result(shift=1))
    assert shifted["rows_correct"] and shifted["columns_correct"]
    assert shifted["lattice"]["correct"] and not shifted["correct"]
    assert shifted["boundaries"]["left"]["integer_error"] == 1
    assert shifted["boundaries"]["left"]["error_cells"] == 1


@pytest.mark.parametrize("translation", [0.0, 1954.0, -853.25, 4096.125])
@pytest.mark.parametrize("offset", [0.0, 0.5, -0.5, 2.5])
def test_lattice_alignment_is_translation_and_periodic_origin_invariant(translation, offset):
    target = {
        "origin_x": 20.0 + translation,
        "origin_y": 24.0 - translation,
        "pitch_x": 20.0,
        "pitch_y": 17.0,
    }
    px, py = 20.125, 17.03125
    ox = (target["origin_x"] + offset) % px
    oy = (target["origin_y"] - 0.25) % py
    for periods in (-5, 0, 7):
        lattice = LatticeConsensus(px, py, ox + periods * px, oy - periods * py, (), (), False)
        record = evaluator._lattice_record(lattice, target)
        assert record["alignment_error_x"] == pytest.approx(abs(offset), abs=1e-10)
        assert record["alignment_error_y"] == pytest.approx(0.25, abs=1e-10)
        assert record["pitch_error_x"] == pytest.approx(0.125)
        assert record["pitch_error_y"] == pytest.approx(0.03125)
        assert record["correct"] == (abs(offset) <= 2.0)


def test_rescore_saved_lattice_preserves_recognition_and_other_failures():
    record = _record(_result())
    target = dict(_entry()["geometry"], origin_x=1954.0, pitch_x=20.0)
    predicted_pitch = 20.125
    predicted_origin = (target["origin_x"] + 0.5) % predicted_pitch
    old_alignment = abs((predicted_origin - target["origin_x"] + 10.0) % 20.0 - 10.0)
    assert old_alignment > 2.0
    record["target_geometry"] = target
    record["lattice"].update({
        "pitch_x": predicted_pitch,
        "origin_x": predicted_origin,
        "pitch_error_x": 0.125,
        "pitch_error_fraction_x": 0.125 / 20.0,
        "alignment_error_x": old_alignment,
        "alignment_error_cells_x": old_alignment / 20.0,
        "correct": False,
    })
    record["correct"] = False
    before = json.dumps(record)
    corrected, wrong_index, missing = evaluator.rescore_global_records([
        record,
        {**record, "boundaries": {**record["boundaries"], "left": {"exact": False}}},
        {**record, "lattice": None, "candidate": None, "rows_correct": False},
    ])
    assert json.dumps(record) == before
    assert corrected["correct"] and corrected["lattice"]["correct"]
    assert corrected["lattice"]["alignment_error_x"] == pytest.approx(0.5)
    assert corrected["lattice"]["alignment_error_cells_x"] == pytest.approx(0.025)
    assert not wrong_index["correct"] and wrong_index["lattice"]["correct"]
    assert not missing["correct"] and missing["lattice"] is None
    for key in record.keys() - {"correct", "lattice"}:
        assert corrected[key] == record[key]
    assert evaluator.summarize_global([record])["all"]["correct_candidates"] == 0
    assert evaluator.summarize_global([corrected])["all"]["correct_candidates"] == 1


def test_missing_candidate_does_not_discard_resolved_sides():
    record = _record(_result(missing_side="right"))
    assert record["candidate"] is None and not record["correct"]
    assert record["boundaries"]["left"]["exact"]
    assert record["boundaries"]["right"]["integer_error"] is None
    assert record["total_disagreement"] is None
    summary = evaluator.summarize_global([record])["all"]
    assert summary["boundaries"]["all"]["exact_accuracy"] == 0.75
    assert summary["boundaries"]["all"]["integer_error"]["count"] == 3
    assert summary["accepted_accuracy"] is None
    assert summary["candidate_conditional_accuracy"] is None


def test_acceptance_and_reconstruction_have_distinct_denominators():
    records = [
        _record(_result()),
        _record(_result(accepted=False)),
        _record(_result(shift=1)),
        _record(_result(missing_side="right")),
    ]
    records[3]["category"] = "medium_complete"
    summary = evaluator.summarize_global(records)
    all_samples = summary["all"]
    assert all_samples["samples"] == 4
    assert all_samples["candidates"] == 3
    assert all_samples["correct_candidates"] == 2
    assert all_samples["candidate_accuracy"] == 0.5
    assert all_samples["candidate_conditional_accuracy"] == pytest.approx(2 / 3)
    assert all_samples["accepted"] == 2
    assert all_samples["correct_accepted"] == 1
    assert all_samples["incorrect_accepted"] == 1
    assert all_samples["correct_rejected"] == 1
    assert all_samples["accepted_accuracy"] == 0.5
    assert all_samples["correct_accepted_rate"] == 0.25
    assert all_samples["timing_ms"]["recognition"]["total"] == 20
    assert summary["by_category"]["small_complete"]["samples"] == 3


def test_historical_occupancy_measurements_remain_readable():
    current = _record(_result())
    assert current["occupancy"] is None
    historical = {
        **current,
        "occupancy": {
            "rectangle_area": 100.0,
            "observed_area": 100.0,
            "interior_mass": 95.0,
            "total_mass": 100.0,
            "interior_confidence": 0.95,
            "explained_fraction": 0.95,
            "coverage": 1.0,
        },
    }
    summary = evaluator.summarize_global([current, historical])["all"]["occupancy"]
    for key, value in (("interior_confidence", 0.95), ("explained_fraction", 0.95), ("coverage", 1.0)):
        assert summary[key]["count"] == 1
        assert summary[key]["mean"] == pytest.approx(value)


def test_unresolved_preliminary_search():
    result = BoundaryAdaptiveResult(
        status="search_unresolved",
        search=SearchResult((0, 0, 160, 144), (), "trial_limit"),
        reasons=("trial_limit",),
    )
    record = _record(result)
    assert record["candidate"] is None and record["lattice"] is None
    assert record["occupancy"] is None and record["total_disagreement"] is None
    assert not any(side["exact"] for side in record["boundaries"].values())
    assert evaluator.summarize_global([record])["all"]["boundaries"]["all"]["missing"] == 4


def test_predictor_normalizes_rgb_and_activates_all_nine_channels():
    class Model(torch.nn.Module):
        def forward(self, tensor):
            assert tensor.shape == (1, 3, 16, 16)
            assert torch.all(tensor[:, 0] == 1)
            assert torch.all(tensor[:, 1:] == 0)
            return torch.zeros((1, 9, 16, 16))

    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    predict = evaluator.ModelPredictor(Model().eval(), torch.device("cpu"))
    (prediction,) = predict((image,), (np.ones((16, 16), dtype=bool),))
    np.testing.assert_array_equal(prediction.phase.x, np.zeros(16))
    np.testing.assert_array_equal(prediction.phase.y, np.zeros(16))
    np.testing.assert_array_equal(prediction.occupancy_statistics, np.full(5, .5))
    for packed in prediction.boundaries:
        np.testing.assert_array_equal(packed[0], np.full(16, 8.))
        np.testing.assert_array_equal(packed[1:], np.full((2, 16), 16.))
    assert predict.calls == 1 and predict.inference_ms >= 0


def test_predictor_batch_size_order_and_forward_pass_accounting():
    sizes = []

    class Model(torch.nn.Module):
        def forward(self, tensor):
            sizes.append(tensor.shape[0])
            return tensor[:, :1].expand(-1, 9, -1, -1)

    images = [np.full((16, 16, 3), i * 40, dtype=np.uint8) for i in range(5)]
    predictor = evaluator.ModelPredictor(Model(), torch.device("cpu"), batch_size=2)
    actual = predictor(images, [np.ones((16, 16), dtype=bool) for _ in images])
    assert sizes == [2, 2, 1]
    assert predictor.calls == 5 and predictor.forward_passes == 3
    for index, prediction in enumerate(actual):
        value = torch.tensor(index * 40 / 255)
        phase = value.tanh().item()
        probability = value.sigmoid().item()
        np.testing.assert_allclose(prediction.phase.x, phase + 1j * phase, atol=1e-7)
        np.testing.assert_allclose(prediction.phase.y, phase + 1j * phase, atol=1e-7)
        np.testing.assert_allclose(prediction.occupancy_statistics, probability, atol=1e-7)
        for packed in prediction.boundaries:
            np.testing.assert_allclose(packed[0], 16 * probability, atol=1e-6)
    with pytest.raises(ValueError, match="batch size"):
        evaluator.ModelPredictor(Model(), torch.device("cpu"), batch_size=0)


def test_new_diagnostics_do_not_change_historical_summary_shape():
    record = _record(_result())
    historical = evaluator.summarize_global([record])["all"]
    assert "forward_passes" not in historical["model_calls"]
    assert "decoding_timings_ms" not in historical
    assert "phase_lattice_methods" not in historical
    assert "prediction_payload_bytes" not in historical
    record["model_calls"]["forward_passes"] = 3
    record["decoding_timings_ms"] = {"lattice": 2.5}
    record["phase_lattice"] = {"method": "global"}
    record["prediction_payload_bytes"] = 2048
    current = evaluator.summarize_global([record])["all"]
    assert current["model_calls"]["forward_passes"]["total"] == 3
    assert current["decoding_timings_ms"]["lattice"]["total"] == 2.5
    assert current["phase_lattice_methods"] == {"global": 1}
    assert current["prediction_payload_bytes"]["total"] == 2048


@pytest.fixture
def saved_run(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    global_root = root / "global"
    (global_root / "images").mkdir(parents=True)
    entries = [_entry()]
    Image.new("RGB", tuple(entries[0]["image_size"])).save(global_root / entries[0]["image"])
    (global_root / "manifest.json").write_text(json.dumps({"samples": entries}))
    (global_root / "generation.json").write_text("{}")
    # The actual global dataset validator has its own tests. Here isolate report
    # persistence with a tiny fixture and a controlled recognition result.
    monkeypatch.setattr(evaluator, "validate_global_dataset", lambda root: {"count": 1})
    checkpoint = tmp_path / "best.pt"
    state = {
        "model_id": BASELINE_MODEL_ID,
        "representation_id": REPRESENTATION_ID,
        "architecture_parameters": {},
        "dataset_identity": "training-identity",
    }
    torch.save(state, checkpoint)
    monkeypatch.setattr(evaluator, "load_checkpoint_model", lambda state: torch.nn.Identity())
    run = SimpleNamespace(
        dataset_root=root,
        checkpoint_path=checkpoint,
        selected_state=state,
        training_dataset_identity="training-identity",
        directory=tmp_path / "run",
    )
    return run, entries


def test_global_run_uses_only_perturbed_box_and_can_reuse_saved_report(saved_run, monkeypatch):
    run, entries = saved_run
    calls = []
    expected, _ = evaluator.perturb_detection_box(entries[0]["geometry"]["visible_box"], seed=42, sample_id="000000")

    def recognize(image, box, padding, predict, *, search_settings, acceptance_settings, inference_policy):
        assert inference_policy == "full_tiles"
        assert image.mode == "RGB" and image.size == (160, 144)
        assert box == expected and padding == 0
        assert acceptance_settings.max_total_disagreement == 0
        calls.append(box)
        return _result()

    monkeypatch.setattr(evaluator, "recognize_boundary_adaptive", recognize)
    root = run.directory / "evaluation"
    (root / "val").mkdir(parents=True)
    (root / "val" / "existing.txt").write_text("keep")
    report = evaluator.evaluate_global_run(run, device="cpu", progress=False)
    assert len(calls) == 1
    assert report["summary"]["all"]["correct_accepted"] == 1
    assert report["settings"]["acceptance_policy"] == "lattice_and_boundary"
    assert report["settings"]["inference_policy"] == report["records"][0]["inference_policy"] == "full_tiles"
    assert report["settings"]["lattice_alignment"] == evaluator.LATTICE_ALIGNMENT
    assert report["settings"]["acceptance_settings"] == {"max_total_disagreement": 0}
    assert report["records"][0]["occupancy"] is None
    assert report["records"][0]["detection_box"] == list(expected)
    assert (root / "val" / "existing.txt").read_text() == "keep"
    assert evaluator.evaluate_global_run(run, device="cpu", progress=False) == report
    assert len(calls) == 1
    with pytest.raises(FileExistsError):
        evaluator.evaluate_global_run(run, device="cpu", fresh=True)
    with pytest.raises(ValueError, match="incompatible"):
        evaluator.evaluate_global_run(run, device="cpu", seed=43)
    with pytest.raises(ValueError, match="incompatible"):
        evaluator.evaluate_global_run(run, device="cpu", search_settings=SearchSettings(max_trials=1))
    monkeypatch.setattr(evaluator, "select_device", lambda *_: pytest.fail("saved inspection selected a device"))
    monkeypatch.setattr(evaluator, "recognition_fingerprint", lambda: "changed-code")
    monkeypatch.setattr(evaluator.torch, "load", lambda *a, **kw: pytest.fail("saved inspection loaded a checkpoint"))
    assert evaluator.load_saved_global_evaluation(root) == report
    # Reports predating the corrected alignment metric remain readable as saved.
    historical = json.loads(json.dumps(report))
    historical["settings"].pop("lattice_alignment")
    historical["settings"].pop("inference_policy")
    historical["records"][0].pop("inference_policy")
    path = root / "global" / "report.json"
    path.write_text(json.dumps(historical))
    (root / "global" / "metadata.json").write_text(json.dumps({
        "settings": historical["settings"],
        "report_sha256": evaluator.file_hash(path),
    }))
    assert evaluator.load_saved_global_evaluation(root) == historical
    # A changed PNG must invalidate inspection even if the manifest is intact.
    image = run.dataset_root / "global" / entries[0]["image"]
    Image.new("RGB", (160, 144), "red").save(image)
    with pytest.raises(ValueError, match="incompatible"):
        evaluator.load_saved_global_evaluation(root)


def test_sparse_global_evaluation_has_distinct_identity(saved_run, monkeypatch):
    from dataclasses import replace
    run, _ = saved_run

    def recognize(*args, inference_policy, **kwargs):
        assert inference_policy == "sparse_tiles"
        return replace(_result(), inference_policy=inference_policy)

    monkeypatch.setattr(evaluator, "recognize_boundary_adaptive", recognize)
    report = evaluator.evaluate_global_run(run, device="cpu", inference_policy="sparse_tiles", progress=False)
    assert report["settings"]["inference_policy"] == report["records"][0]["inference_policy"] == "sparse_tiles"
    assert evaluator.load_saved_global_evaluation(run.directory / "evaluation") == report
    with pytest.raises(ValueError, match="incompatible"):
        evaluator.evaluate_global_run(run, device="cpu", progress=False)


def test_failed_global_evaluation_is_not_reused(saved_run, monkeypatch):
    run, _ = saved_run

    def fail(*args, **kwargs):
        raise RuntimeError("inference failed")

    monkeypatch.setattr(evaluator, "recognize_boundary_adaptive", fail)
    root = run.directory / "evaluation"
    with pytest.raises(RuntimeError, match="inference failed"):
        evaluator.evaluate_global_run(run, device="cpu", progress=False)
    assert (root / "global").is_dir()
    assert not (root / "global" / "metadata.json").exists()
    with pytest.raises(ValueError, match="incompatible"):
        evaluator.evaluate_global_run(run, device="cpu", progress=False)
    with pytest.raises(ValueError, match="incompatible"):
        evaluator.load_saved_global_evaluation(root)


def test_screenshot_evaluation_runs_real_adaptive_pipeline(tmp_path):
    from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
    from grid_geometry.recognition.phase_evidence import compact_oracle

    box = (80, 80, 176, 176)
    geometry = PhaseGeometry(80, 80, 12, 12, box)
    y, x = np.indices((256, 256), dtype=np.uint8)
    image = Image.fromarray(np.stack((x, y, np.full_like(x, 255)), axis=-1))
    entry = _entry()
    entry.update({
        "image_size": [256, 256],
        "board_dimensions": [8, 8],
        "geometry": {
            "origin_x": 80.0,
            "origin_y": 80.0,
            "pitch_x": 12.0,
            "pitch_y": 12.0,
            "visible_box": list(box),
        },
    })
    (tmp_path / "images").mkdir()
    image.save(tmp_path / entry["image"])

    class Oracle:
        calls = 0
        inference_ms = 0.0

        def __call__(self, canvases, known_masks):
            return compact_oracle(self.predict_fields)(canvases, known_masks)

        def predict_fields(self, canvas):
            self.calls += 1
            known = canvas[:, :, 2] == 255
            ys, xs = np.nonzero(known)
            iy, ix = int(ys[0]), int(xs[0])
            left = int(canvas[iy, ix, 0]) - ix
            top = int(canvas[iy, ix, 1]) - iy
            fields, phase_mask, _ = phase_targets(
                (canvas.shape[1], canvas.shape[0]),
                geometry.transformed(1, 1, -left, -top),
                known_mask=known,
            )
            fields[:4, ~phase_mask] = 0
            return fields

    predict = Oracle()
    records = evaluator.evaluate_screenshots(
        tmp_path, [entry], predict,
        search_settings=SearchSettings(input_size=(160, 160), max_trials=1),
        progress=False,
    )
    record = records[0]
    assert record["correct"], record["reasons"]
    assert record["candidate"]["rows"] == record["candidate"]["columns"] == 8
    assert record["model_calls"]["total"] == predict.calls
    assert record["search"]["observations"]
    assert all(item["predicted"] for item in record["search"]["observations"])
    assert record["phase_lattice"]["method"] == "global"
    assert record["occupancy"] is None
    assert record["model_calls"]["coverage"] == 0
    assert record["search"]["coverage_observations"] == 0
    assert "occupancy_fusion" not in record["decoding_timings_ms"]
    for distribution in evaluator.summarize_global(records)["all"]["occupancy"].values():
        assert distribution["count"] == 0 and distribution["mean"] is None
    assert len(record["phase_lattice"]["checks"]) == record["search"]["unique_observations"] - record["search"]["coverage_observations"]
    json.dumps(evaluator._json_value(records), allow_nan=False)
