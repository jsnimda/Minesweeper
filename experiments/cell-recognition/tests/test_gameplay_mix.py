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
from synthetic_scenes.sampling.policies.gameplay import GameplayPolicy


@pytest.mark.parametrize('probability,mode', [(0, 'balanced'), (1, 'normal')])
def test_mode_endpoints_and_shared_domains(probability, mode):
    config = GenerationConfig(normal_probability=probability, random_probability=0)
    policy = config.sample_policy(Random(3))
    assert policy.gameplay.generation_mode == mode
    assert policy.board.mine_density_range == ((.05, .25) if mode == 'normal' else (.2, .4))
    assert policy.board.use_standard_mine_counts == (mode == 'normal')
    for name in ('appearance', 'capture', 'game_ui', 'desktop'):
        assert getattr(policy, name) == getattr(config.sampling, name)
    assert policy.board.cell_size_distribution == config.sampling.board.cell_size_distribution
    assert policy.board.board_size_weights == config.sampling.board.board_size_weights


def test_default_distribution_and_mine_counts():
    config = GenerationConfig(normal_probability=.6, random_probability=0)
    rng = Random(120)
    counts = Counter()
    modes = Counter()
    for _ in range(4000):
        policy = config.sample_policy(rng)
        board = sample_board(rng, board_count=1, policy=policy.board)
        game = sample_gameplay(rng, policy=policy.gameplay)
        mode = game['generation_mode']
        modes[mode] += 1
        category = game['status'] if game['category'] == 'finished' else game['category']
        counts[mode, category] += 1
        area = board['rows'] * board['columns']
        if mode == 'normal' and board['branch'] != 'variable':
            assert board['mine_count'] == {'beginner': 10, 'intermediate': 40, 'expert': 99}[board['branch']]
        else:
            lo, hi = policy.board.mine_density_range
            assert round(area * lo) <= board['mine_count'] <= round(area * hi)
    assert modes['normal'] / 4000 == pytest.approx(.6, abs=.035)
    for mode, expected in [('normal', [15, 15, 20, 25, 15, 4, 6]),
                           ('balanced', [0, 0, 10, 35, 15, 10, 30])]:
        for category, percent in zip(('hidden', 'very_early', 'early', 'mid', 'late', 'won', 'lost'), expected, strict=True):
            if percent == 0:
                assert counts[mode, category] == 0
            else:
                assert counts[mode, category] / modes[mode] == pytest.approx(percent / 100, abs=.04)


def test_hidden_normal_board_simulation():
    config = GenerationConfig(normal_probability=1, random_probability=0, normal_gameplay=GameplayPolicy(progress_category_weights={'hidden': 1}))
    gameplay = sample_gameplay(Random(0), policy=config.sample_policy(Random(0)).gameplay)
    game = generate_game(status=gameplay['status'], progress=gameplay['progress'], elapsed_seconds=gameplay['elapsed_seconds'], mode=gameplay['generation_mode'])
    assert gameplay['category'] == 'hidden'
    assert game['generation_mode'] == 'normal' and game['status'] == 'new'
    assert not game['revealed'].any() and not game['flags'].any()


@pytest.mark.parametrize('key,value', [
    ('normal_probability', True), ('normal_probability', -0.1), ('normal_probability', 1.1),
    ('normal_probability', float('nan')), ('normal_probability', '0.6'),
    ('normal_mine_density_range', (0, .25)), ('normal_mine_density_range', (.3, .2)),
    ('normal_mine_density_range', (.1, 1)), ('normal_use_standard_mine_counts', 1),
])
def test_invalid_mix_options(key, value):
    with pytest.raises(ValueError, match=key):
        GenerationConfig(**{key: value})
    data = GenerationConfig().to_dict()
    data[key] = value
    with pytest.raises(ValueError, match=key):
        SavedGenerationConfig(data)


def test_branch_mode_validation_and_fingerprint():
    config = GenerationConfig()
    with pytest.raises(ValueError, match='normal_gameplay'):
        replace(config, normal_gameplay=config.sampling.gameplay)
    with pytest.raises(ValueError, match='balanced branch'):
        replace(config, sampling=replace(config.sampling, gameplay=config.normal_gameplay))
    for change in (dict(normal_probability=.4), dict(normal_mine_density_range=(.15, .25)),
                   dict(normal_use_standard_mine_counts=False),
                   dict(normal_gameplay=replace(config.normal_gameplay, question_mark_probability=0))):
        assert config_fingerprint(replace(config, **change)) != config_fingerprint(config)
    data = config.to_dict()
    data['normal_gameplay']['generation_mode'] = 'balanced'
    with pytest.raises(ValueError, match='generation_mode'):
        SavedGenerationConfig(data)


def _rehash(manifest, annotation):
    manifest['config_sha256'] = config_fingerprint(SavedGenerationConfig(manifest['generation_config']))
    annotation['config_sha256'] = manifest['config_sha256']


def _as_normal(manifest, annotation):
    p = annotation['provenance']
    p.update(generation_mode='normal', mine_count=10, mine_density=10/81, realized_progress=1/71)
    sampled = p['sampling']['games'][0]
    sampled['generation_mode'] = 'normal'
    sampled['board']['mine_count'] = 10
    for name in ('requested_scene', 'fitted_scene', 'resolved_scene'):
        p[name]['windows'][0]['content'].update(generation_mode='normal', mine_count=10, question_mark_limit=1)


def test_normal_annotation_uses_normal_mine_counts(record_v5):
    manifest, annotation = record_v5
    _as_normal(manifest, annotation)
    validate_annotation(annotation, manifest=manifest)
    manifest['generation_config']['normal_use_standard_mine_counts'] = False
    manifest['generation_config']['normal_mine_density_range'] = [.2, .25]
    _rehash(manifest, annotation)
    with pytest.raises(ValueError, match='density range'):
        validate_annotation(annotation, manifest=manifest)


def test_hidden_normal_annotation(record_v5, set_targets):
    manifest, annotation = record_v5
    _as_normal(manifest, annotation)
    p, source = annotation['provenance'], annotation['source']
    source.update(status='new', cell_states=[[9]*9 for _ in range(9)], opened_surfaces=[[False]*9 for _ in range(9)])
    p.update(requested_progress=0, realized_progress=0, revealed_count=0, flag_count=0, visible_question_marks=0, elapsed_seconds=0)
    p['sampling']['games'][0]['gameplay_category'] = 'hidden'
    for name in ('requested_scene', 'fitted_scene', 'resolved_scene'):
        game = p[name]['windows'][0]['content']
        game.update(status='new', progress=0, elapsed_seconds=0)
        del game['question_mark_limit']
    set_targets(annotation)
    validate_annotation(annotation, manifest=manifest)
    manifest['generation_config']['normal_gameplay']['progress_category_weights']['hidden'] = 0
    _rehash(manifest, annotation)
    with pytest.raises(ValueError, match='gameplay category disabled'):
        validate_annotation(annotation, manifest=manifest)


@pytest.mark.parametrize('mode,probability', [('normal', 0), ('balanced', 1)])
def test_disabled_mode_rejected(record_v5, mode, probability):
    manifest, annotation = record_v5
    if mode == 'normal':
        _as_normal(manifest, annotation)
    manifest['generation_config']['normal_probability'] = probability
    _rehash(manifest, annotation)
    with pytest.raises(ValueError, match='Generation mode disabled'):
        validate_annotation(annotation, manifest=manifest)


def test_normal_question_mark_policy(record_v5):
    manifest, annotation = record_v5
    _as_normal(manifest, annotation)
    manifest['generation_config']['normal_gameplay']['question_mark_probability'] = 0
    _rehash(manifest, annotation)
    with pytest.raises(ValueError, match='question mark requests disabled'):
        validate_annotation(annotation, manifest=manifest)


def test_old_generator_revision_is_rejected(record_v5):
    manifest, _ = record_v5
    manifest['provenance']['generator_revision'] = 'cell-recognition-board-export-v6'
    with pytest.raises(ValueError, match='current generator revision'):
        validate_manifest(manifest)


def test_normal_defaults_overrides_and_historical_configuration():
    from synthetic_scenes.sampling.policies.board import BoardPolicy

    config = GenerationConfig(normal_probability=1, random_probability=0)
    assert config.normal_gameplay == GameplayPolicy()
    assert config.normal_mine_density_range == BoardPolicy().mine_density_range
    gameplay = GameplayPolicy(progress_category_weights={'very_early': 1})
    override = GenerationConfig(normal_probability=1, random_probability=0, normal_gameplay=gameplay,
                                normal_mine_density_range=(.12, .13), normal_use_standard_mine_counts=False)
    selected = override.sample_policy(Random(0))
    assert selected.gameplay == gameplay
    assert selected.board.mine_density_range == (.12, .13)
    assert not selected.board.use_standard_mine_counts
    saved = config.to_dict()
    for policy in (saved['normal_gameplay'], saved['sampling']['gameplay']):
        policy['progress_category_weights'].pop('very_early', None)
        policy['progress_ranges'].pop('very_early')
    saved['normal_gameplay']['progress_category_weights'] = {'hidden': 15, 'early': 25, 'mid': 30, 'late': 20, 'finished': 10}
    saved['normal_mine_density_range'] = (.1, .25)
    assert GenerationConfig.from_dict(saved).to_dict() == saved
    assert config_fingerprint(SavedGenerationConfig(saved)) == config_fingerprint(GenerationConfig.from_dict(saved))
    saved['normal_gameplay']['progress_category_weights']['very_early'] = 1
    with pytest.raises(ValueError, match='very_early'):
        SavedGenerationConfig(saved)


def test_very_early_provenance_obeys_saved_range(record_v5):
    manifest, annotation = record_v5
    _as_normal(manifest, annotation)
    p = annotation['provenance']
    p['sampling']['games'][0]['gameplay_category'] = 'very_early'
    p['requested_progress'] = .02
    for name in ('requested_scene', 'fitted_scene', 'resolved_scene'):
        p[name]['windows'][0]['content']['progress'] = .02
    validate_annotation(annotation, manifest=manifest)
    manifest['generation_config']['normal_gameplay']['progress_ranges']['very_early'] = [.03, .05]
    _rehash(manifest, annotation)
    with pytest.raises(ValueError, match='active progress'):
        validate_annotation(annotation, manifest=manifest)


def test_normal_active_request_won_with_question_mark_limit(record_v5, set_targets):
    manifest, annotation = record_v5
    _as_normal(manifest, annotation)
    p, source = annotation['provenance'], annotation['source']
    cells = [0] * 71 + [10] * 10
    matrix = [cells[i:i + 9] for i in range(0, 81, 9)]
    source.update(status='won', cell_states=matrix,
                  opened_surfaces=[[state <= 8 for state in row] for row in matrix])
    p.update(revealed_count=71, flag_count=10, visible_question_marks=0, realized_progress=1.)
    set_targets(annotation)
    validate_annotation(annotation, manifest=manifest)
