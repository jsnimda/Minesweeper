"""Mixed gameplay sampling and saved-branch validation without rendering."""
from collections import Counter
from dataclasses import replace
from random import Random

import pytest

from cell_recognition.dataset.generation_config import GenerationConfig
from cell_recognition.dataset.schema import SavedGenerationConfig, config_fingerprint, validate_annotation, validate_manifest
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.sampling.board import sample_board
from synthetic_scenes.sampling.gameplay import sample_gameplay


@pytest.mark.parametrize("mode", ["normal", "random"])
def test_mode_endpoints(mode):
    config = GenerationConfig()
    config = replace(config, gameplay_mode_weights={mode: 1})
    assert config.sample_mode(Random(3)) == mode
    assert GenerationConfig.from_dict(config.to_dict()) == config


def test_default_distribution_and_mine_counts():
    config = GenerationConfig()
    assert config.gameplay_mode_weights == {"normal": 50, "random": 50}
    assert "gameplay_mode_weights" not in config.sampling.gameplay.to_dict()
    rng = Random(120)
    modes = Counter(config.sample_mode(rng) for _ in range(4000))
    assert modes['normal'] / 4000 == pytest.approx(.5, abs=.035)
    assert set(modes) == {'normal', 'random'}
    counts = Counter()
    for _ in range(4000):
        board = sample_board(rng, board_count=1, policy=config.sampling.board)
        game = sample_gameplay(rng, policy=config.sampling.gameplay)
        category = game['status'] if game['category'] == 'finished' else game['category']
        counts[category] += 1
        if board['branch'] != 'variable':
            assert board['mine_count'] == {'beginner': 10, 'intermediate': 40, 'expert': 99}[board['branch']]
    for category, percent in zip(('hidden', 'very_early', 'early', 'mid', 'late', 'won', 'lost'),
                                 [15, 15, 20, 20, 15, 6, 9], strict=True):
        assert counts[category] / 4000 == pytest.approx(percent / 100, abs=.04)


@pytest.mark.parametrize('weights', [{'balanced': 1}, {'normal': 0}, {'random': -1}, {'normal': True}])
def test_invalid_mix_options(weights):
    with pytest.raises(ValueError):
        GenerationConfig(gameplay_mode_weights=weights)
    data = GenerationConfig().to_dict()
    data['gameplay_mode_weights'] = weights
    with pytest.raises(ValueError):
        SavedGenerationConfig(data)


def test_mode_fingerprint():
    config = GenerationConfig()
    assert config_fingerprint(replace(config, gameplay_mode_weights={'normal': 1})) != config_fingerprint(config)


def _rehash(manifest, annotation):
    manifest['config_sha256'] = config_fingerprint(SavedGenerationConfig(manifest['generation_config']))
    annotation['config_sha256'] = manifest['config_sha256']


def test_normal_annotation_uses_normal_mine_counts(record_v5):
    manifest, annotation = record_v5
    validate_annotation(annotation, manifest=manifest)
    manifest['generation_config']['sampling']['board']['use_standard_mine_counts'] = False
    manifest['generation_config']['sampling']['board']['mine_density_range'] = [.2, .25]
    _rehash(manifest, annotation)
    with pytest.raises(ValueError, match='density range'):
        validate_annotation(annotation, manifest=manifest)


def test_hidden_normal_annotation(record_v5, set_targets):
    manifest, annotation = record_v5
    p, source = annotation['provenance'], annotation['source']
    source.update(status='new', cell_states=[[9]*9 for _ in range(9)], opened_surfaces=[[False]*9 for _ in range(9)])
    p.update(requested_progress=0, realized_progress=0, revealed_count=0, flag_count=0, visible_question_marks=0, elapsed_seconds=0)
    p['sampling']['games'][0]['gameplay_category'] = 'hidden'
    for name in ('requested_scene', 'fitted_scene', 'resolved_scene'):
        game = p[name]['windows'][0]['content']
        game.update(status='new', progress=0, elapsed_seconds=0)
    set_targets(annotation)
    validate_annotation(annotation, manifest=manifest)
    manifest['generation_config']['sampling']['gameplay']['progress_category_weights']['hidden'] = 0
    _rehash(manifest, annotation)
    with pytest.raises(ValueError, match='gameplay category disabled'):
        validate_annotation(annotation, manifest=manifest)


def test_disabled_mode_rejected(record_v5):
    manifest, annotation = record_v5
    manifest['generation_config']['gameplay_mode_weights'] = {'random': 1}
    _rehash(manifest, annotation)
    with pytest.raises(ValueError, match='Generation mode disabled'):
        validate_annotation(annotation, manifest=manifest)


def test_old_generator_revision_is_rejected(record_v5):
    manifest, _ = record_v5
    manifest['provenance']['generator_revision'] = 'cell-recognition-board-export-v6'
    with pytest.raises(ValueError, match='current generator revision'):
        validate_manifest(manifest)


def test_very_early_provenance_obeys_saved_range(record_v5):
    manifest, annotation = record_v5
    p = annotation['provenance']
    p['sampling']['games'][0]['gameplay_category'] = 'very_early'
    p['requested_progress'] = .02
    for name in ('requested_scene', 'fitted_scene', 'resolved_scene'):
        p[name]['windows'][0]['content']['progress'] = .02
    validate_annotation(annotation, manifest=manifest)
    manifest['generation_config']['sampling']['gameplay']['progress_ranges']['very_early'] = [.03, .05]
    _rehash(manifest, annotation)
    with pytest.raises(ValueError, match='active progress'):
        validate_annotation(annotation, manifest=manifest)


def test_normal_active_request_won(record_v5, set_targets):
    manifest, annotation = record_v5
    p, source = annotation['provenance'], annotation['source']
    cells = [0] * 71 + [10] * 10
    matrix = [cells[i:i + 9] for i in range(0, 81, 9)]
    source.update(status='won', cell_states=matrix,
                  opened_surfaces=[[state <= 8 for state in row] for row in matrix])
    p.update(revealed_count=71, flag_count=10, visible_question_marks=0, realized_progress=1.)
    set_targets(annotation)
    validate_annotation(annotation, manifest=manifest)
