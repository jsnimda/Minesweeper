"""Random visual boards through the dataset pipeline."""
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from cell_recognition.dataset import BoardDataset, validate_dataset
from cell_recognition.dataset.generation_config import GenerationConfig
from cell_recognition.dataset.generator import generate_dataset
from cell_recognition.dataset.schema import (SavedGenerationConfig, build_annotation, config_fingerprint,
                                              source_pitch, validate_annotation, validate_provenance)
from cell_recognition.dataset.source import generate_source


def config_for(style='classic', weights=None, policy_name="extended"):
    config = GenerationConfig(policy=policy_name, train=2, val=1, test=0, progress=False)
    policy = config.sampling
    appearance = replace(policy.appearance, style=replace(policy.appearance.style,
                         board_style_weights={style: 1}, appearance_mode_weights={'default': 1}))
    board = replace(policy.board, board_size_weights={'beginner': 1})
    return replace(config, policy=None, gameplay_mode_weights=weights or {'random': 1},
                   sampling=replace(policy, appearance=appearance, board=board))


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize("policy", ["safe", "extended"])
def test_source_and_annotation_roundtrip(style, policy):
    config = config_for(style, policy_name=policy)
    image, annotations, p = generate_source(split='train', index=0, attempt=0, config=config)
    second, other, other_p = generate_source(split='train', index=0, attempt=0, config=config)
    assert image.tobytes() == second.tobytes() and annotations == other and p == other_p
    annotation = build_annotation(image, annotations, p, split='train', sample_id='000000',
                                  config_sha256=config_fingerprint(config), attempt=0)
    annotation = json.loads(json.dumps(annotation))
    validate_annotation(annotation)
    validate_provenance(annotation, np.asarray(annotation['source']['cell_states']),
                        source_pitch(annotation['source']), SavedGenerationConfig(config.to_dict()))
    sampled = annotation['provenance']['sampling']['games'][0]
    assert 'symbol_legibility_enabled' not in sampled
    assert sampled['min_flag_size'] == list(config.sampling.legibility.min_flag_size)
    assert sampled['min_mine_size'] == list(config.sampling.legibility.min_mine_size)
    for key in ('min_flag_size', 'min_mine_size'):
        bad = deepcopy(annotation)
        bad['provenance']['sampling']['games'][0][key][0] += 1
        with pytest.raises(ValueError, match='symbol minimum'):
            validate_provenance(bad, np.asarray(bad['source']['cell_states']),
                                source_pitch(bad['source']), SavedGenerationConfig(config.to_dict()))
    assert annotation['source']['status'] is None
    assert annotation['provenance']['generation_mode'] == 'random'
    for key in ('mine_count', 'mine_density', 'requested_progress', 'realized_progress', 'elapsed_seconds'):
        assert annotation['provenance'][key] is None
    corrupt = deepcopy(annotation)
    corrupt['source']['board_id'] = 'board-' + '0' * 64
    with pytest.raises(ValueError, match='identity'):
        validate_annotation(corrupt)


def test_marker_annotations_roundtrip():
    config = config_for()
    image, annotations, p = generate_source(split='train', index=0, attempt=0, config=config)
    annotation = build_annotation(image, annotations, p, split='train', sample_id='000000',
                                  config_sha256=config_fingerprint(config), attempt=0)
    markers = np.asarray(annotation['source']['starting_markers'])
    assert markers.sum() > 1
    assert np.all(np.asarray(annotation['source']['cell_states'])[markers] == 9)
    assert np.all(np.asarray(annotation['targets']['content'])[markers] == 0)
    assert np.all(np.asarray(annotation['targets']['surface_valid'])[markers])
    annotation['source']['starting_markers'] = np.zeros_like(markers).tolist()
    with pytest.raises(ValueError, match='identity'):
        validate_annotation(annotation)


def test_bounded_random_export_and_loading(tmp_path):
    root = tmp_path / 'random'
    generate_dataset(root, config_for())
    report = validate_dataset(root, level='extraction')
    assert report['valid'] and report['generation_report']['status'] == 'matched'
    stats = report['statistics']
    assert stats['board_distributions']['generation_mode'] == {'random': 3}
    assert 'gameplay_state' not in stats['board_distributions']
    assert 'mine_count' not in stats['board_distributions']
    sample = BoardDataset(root, split='train')[0]
    assert sample.metadata.provenance['generation_mode'] == 'random'
    assert sample.metadata.starting_markers.any()
    assert np.all(sample.metadata.visible[sample.metadata.starting_markers] == 9)
    assert sample.extract().flatten().images.shape[0] == 81
    from cell_recognition.data import TorchBoardDataset, NativeBoardDataset
    source = BoardDataset(root, split='train')
    assert TorchBoardDataset(source)[0].visible.numel() == 81
    assert NativeBoardDataset(source)[0].board.metadata.provenance['generation_mode'] == 'random'
    ids = [json.loads(path.read_text())['source']['board_id'] for path in root.glob('*/[0-9]*/annotation.json')]
    assert len(ids) == len(set(ids))


def test_mixed_modes_exclude_random_from_gameplay_statistics(tmp_path):
    root = tmp_path / 'mixed'
    config = replace(config_for(weights={'normal': 3, 'random': 4}), train=20, val=0)
    generate_dataset(root, config)
    report = validate_dataset(root, level='metadata')
    assert report['valid']
    stats = report['statistics']['board_distributions']
    modes = stats['generation_mode']
    assert set(modes) == {'normal', 'random'}
    assert sum(stats['gameplay_state'].values()) == modes['normal']
    assert sum(stats['mine_count'].values()) == modes['normal']


def test_duplicate_visual_identity_is_rejected_across_splits(tmp_path, monkeypatch):
    from cell_recognition.dataset import source
    from cell_recognition.dataset.generator import GenerationExhaustedError
    from synthetic_scenes.minesweeper.visual_board import VisualBoard
    monkeypatch.setattr(source, 'generate_visual_board',
                        lambda rows, columns, **kwargs: VisualBoard(np.zeros((rows, columns), dtype=np.int8),
                                                                    np.zeros((rows, columns), dtype=bool)))
    config = replace(config_for(), train=1, val=1, max_attempts=2)
    with pytest.raises(GenerationExhaustedError, match='cross_split_board'):
        generate_dataset(tmp_path / 'duplicates', config)


@pytest.mark.parametrize("policy", ["safe", "extended"])
def test_policy_export_repeatability(tmp_path, policy):
    from cell_recognition.dataset.generation_config import preset

    config = preset("smoke", policy=policy, train=2, val=1, test=1, workers=1, progress=False)
    exports = []
    for run in ("first", "second"):
        root = tmp_path / run / "sample"
        root.parent.mkdir()
        generate_dataset(root, config)
        assert validate_dataset(root, level="extraction")["valid"]
        for split in ("train", "val", "test"):
            dataset = BoardDataset(root, split)
            assert len(dataset) == getattr(config, split)
            assert dataset.manifest["generation_config"]["policy"] == policy
        exports.append({path.relative_to(root): path.read_bytes()
                        for path in root.glob("*/*/*") if path.is_file()})
    assert exports[0] and exports[0] == exports[1]
