"""Geometry source preflight preserves sampled native cell sizes."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from grid_geometry.dataset import generator, source
from grid_geometry.dataset.sampling_config import GenerationConfig, GeometrySamplingConfig
from grid_geometry.sampling import ObservationPolicy


class ReachedRender(Exception):
    pass


def install_scene(monkeypatch, fitted_size):
    calls = []

    def sample(rng, *, mode, policy, split):
        calls.append(mode)
        request = {
            "mode": mode,
            "screen": {
                "width": 100,
                "height": 100,
                "scale": 1,
            },
            "desktop": {},
            "layout_seed": 1,
            "windows": [{
                "type": "minesweeper",
                "content": {
                    "rows": 8,
                    "columns": 9,
                    "seed": 42,
                    "appearance": {
                        "cell_size": 16,
                        "zoom": 1,
                    },
                },
            }],
        }
        return {
            "scene": request,
            "capture": {
                "resize_factor": 1.0,
                "resampling": Image.Resampling.LANCZOS,
                "blur": 0.0,
                "brightness": 1.0,
                "contrast": 1.0,
                "jpeg_quality": None,
            },
            "metadata": {"games": [{"symbol_legibility_enabled": False}]},
        }

    def prepare(request, **kwargs):
        assert request["windows"][0]["content"]["rows"] == 8
        assert request["windows"][0]["content"]["columns"] == 9
        assert kwargs["minimum_fit_size"] == 16
        return SimpleNamespace(window_plan={
            0: {
                "cell_size": fitted_size,
            },
        })

    def render(*args, **kwargs):
        raise ReachedRender

    monkeypatch.setattr(source, "sample_scene", sample)
    monkeypatch.setattr(source, "prepare_scene", prepare)
    monkeypatch.setattr(source, "render_prepared", render)
    return calls


def settings():
    observation = ObservationPolicy()
    weights = observation.source_mode_weights
    weights["interior"] = {
        "desktop": 1,
    }
    weights["boundary"] = {
        "desktop": 1,
    }
    observation = replace(observation, negative_probability=0, source_mode_weights=weights)
    return GenerationConfig(sampling=GeometrySamplingConfig(observation=observation), max_attempts=3)


def task(tmp_path):
    excluded = tmp_path / "excluded.json"
    excluded.write_text("[]")
    return {
        "root": str(tmp_path),
        "split": "train",
        "index": 0,
        "excluded_path": str(excluded),
    }


@pytest.mark.parametrize("legacy", [False, True], ids=["directional", "legacy"])
def test_fitted_cell_size_reduction_is_rejected_before_render(monkeypatch, tmp_path, legacy):
    calls = install_scene(monkeypatch, fitted_size=15)
    attempts = generator.AttemptCounters()
    monkeypatch.setattr(generator, "AttemptCounters", lambda: attempts)
    config = settings()
    if legacy:
        policy = config.sampling.policy
        capture = replace(policy.capture, resampling_weights=policy.capture.upsampling_weights,
                          upsampling_weights=None, downsampling_weights=None)
        sampling = replace(config.sampling, policy=replace(policy, capture=capture))
        config = replace(config, sampling=sampling)
    with pytest.raises(RuntimeError, match="after 3 attempts") as error:
        generator._generate_one(task(tmp_path), config=config)
    assert calls == ["desktop"] * 3
    assert isinstance(error.value.__cause__, source.SourceRejected)
    assert error.value.__cause__.reason == "source_fit"
    assert error.value.__cause__.sampled_games[0]["appearance"]["cell_size"] == 16
    summary = attempts.result()
    assert summary["rejection_reasons"] == {
        "source_fit": 3,
    }
    assert summary["by"]["source_mode"]["desktop"]["attempted"] == 3
    if legacy:
        assert summary["by"]["interpolation"]["LANCZOS"]["attempted"] == 3
        assert summary["availability"]["interpolation"] == {
            "available": 3, "unavailable": 0, "inapplicable": 0,
        }
    else:
        assert "interpolation" not in summary["by"]
        assert summary["availability"]["interpolation"] == {
            "available": 0, "unavailable": 3, "inapplicable": 0,
        }
    assert summary["boards_by_containing_attempt_outcome"]["rows"]["8"]["attempted"] == 3
    assert summary["boards_by_containing_attempt_outcome"]["sampled_cell_size"]["12-19"]["attempted"] == 3


def test_unchanged_fitting_reaches_render(monkeypatch, tmp_path):
    calls = install_scene(monkeypatch, fitted_size=16)
    with pytest.raises(ReachedRender):
        generator._generate_one(task(tmp_path), config=settings())
    assert calls == ["desktop"]
