"""Schema 3 exporter orchestration and worker determinism."""
from copy import deepcopy
from dataclasses import replace
import json

from PIL import Image
import pytest

pytest.importorskip('synthetic_scenes')

from cell_recognition.dataset import BoardDataset, validate_dataset
from cell_recognition.dataset import generator
from cell_recognition.dataset.generation_config import GenerationConfig
from synthetic_scenes.source_rejection import SourceRejected
from test_schema_v3 import record_v3


def _local_config(**overrides):
    config = GenerationConfig(train=2, val=1, test=0, progress=False)
    policy = config.sampling
    board = replace(policy.board, board_size_weights={'beginner': 1})
    gameplay = replace(policy.gameplay, progress_category_weights={'finished': 1},
                       finished_status_weights={'won': 1})
    style = replace(policy.appearance.style, appearance_mode_weights={'default': 1},
                    board_style_weights={'classic': 1})
    appearance = replace(policy.appearance, style=style)
    return replace(config, sampling=replace(policy, board=board, gameplay=gameplay, appearance=appearance), **overrides)


def test_spawned_and_sequential_export_match(tmp_path):
    config = _local_config()
    roots = (tmp_path / 'one', tmp_path / 'two')
    first = generator.generate_dataset(roots[0], config)
    second = generator.generate_dataset(roots[1], replace(config, workers=2))
    assert first['config_sha256'] == second['config_sha256']
    for split in ('train', 'val', 'test'):
        for index in range(getattr(config, split)):
            for name in ('image.png', 'annotation.json'):
                path = f'{split}/{index:06d}/{name}'
                assert (roots[0] / path).read_bytes() == (roots[1] / path).read_bytes()
    for root in roots:
        report = validate_dataset(root, level='extraction')
        assert report['valid'] and report['generation_report']['status'] == 'matched'
        assert not (root / generator.INCOMPLETE_MARKER).exists()


def test_bounded_retry_failure_and_incomplete_marker(tmp_path, monkeypatch):
    def reject(**kwargs):
        raise SourceRejected('too large', reason='source_fit')
    monkeypatch.setattr(generator, 'generate_source', reject)
    root = tmp_path / 'failed'
    config = _local_config(train=1, val=0, max_attempts=2)
    with pytest.raises(generator.GenerationExhaustedError):
        generator.generate_dataset(root, config)
    report = json.loads((root / generator.REPORT_NAME).read_text())
    assert (root / generator.INCOMPLETE_MARKER).exists()
    assert not (root / 'dataset.json').exists()
    assert report['splits']['train']['attempts'] == 2
    assert report['splits']['train']['rejection_reasons'] == {'source_fit': 2}
    assert report['failure']['sample_id'] == '000000'


def test_unexpected_error_is_not_rejected(tmp_path, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError('unexpected implementation error')
    monkeypatch.setattr(generator, 'generate_source', fail)
    root = tmp_path / 'failed'
    with pytest.raises(RuntimeError, match='unexpected implementation error'):
        generator.generate_dataset(root, _local_config(train=1, val=0))
    report = json.loads((root / generator.REPORT_NAME).read_text())
    assert report['splits']['train']['attempts'] == 1
    assert report['splits']['train']['rejections'] == 0
    assert (root / generator.INCOMPLETE_MARKER).exists()


def test_retry_export_report_and_corruption(tmp_path, monkeypatch, record_v3):
    _, original = record_v3
    calls = []
    def sample(**kwargs):
        calls.append(kwargs['attempt'])
        if kwargs['attempt'] == 0:
            raise SourceRejected('retry', reason='source_fit')
        return Image.new('RGB', (187, 187)), {}, {}
    def annotation(image, annotations, provenance, *, split, sample_id, config_sha256, attempt):
        result = deepcopy(original)
        result['config_sha256'] = config_sha256
        result['provenance']['attempt'] = attempt
        result['provenance']['attempt_seed'] = f'42:{split}:0:{attempt}:scene'
        return result
    monkeypatch.setattr(generator, 'generate_source', sample)
    monkeypatch.setattr(generator, 'build_annotation', annotation)
    root = tmp_path / 'ok'
    config = GenerationConfig(train=1, val=0, test=0, progress=False)
    summary = generator.generate_dataset(root, config)
    assert calls == [0, 1]
    assert summary['schema_version'] == 3
    assert summary['splits']['train']['rejection_reasons'] == {'source_fit': 1}
    result = validate_dataset(root, level='extraction')
    assert result['valid'] and result['generation_report']['status'] == 'matched'
    assert result['statistics']['cells'] == 81
    assert result['statistics']['supervision']['visible']['counts']['five'] == 1
    path = root / generator.REPORT_NAME
    saved = json.loads(path.read_text())
    saved['splits']['train']['attempts'] += 1
    path.write_text(json.dumps(saved))
    result = validate_dataset(root)
    assert not result['valid'] and result['generation_report']['status'] == 'mismatch'
    saved['splits']['train']['attempts'] -= 1
    saved['statistics']['supervision']['visible']['counts']['five'] = 0
    path.write_text(json.dumps(saved))
    result = validate_dataset(root)
    assert not result['valid'] and result['generation_report']['status'] == 'mismatch'
    path.unlink()
    assert not validate_dataset(root)['valid']


def test_test_only_export_and_empty_split_validation(tmp_path, monkeypatch, record_v3):
    _, original = record_v3

    def sample(**kwargs):
        return Image.new("RGB", (187, 187)), {}, {}

    def annotation(image, annotations, provenance, *, split, sample_id, config_sha256, attempt):
        result = deepcopy(original)
        result.update(split=split, sample_id=sample_id, config_sha256=config_sha256)
        result["provenance"]["attempt"] = attempt
        result["provenance"]["attempt_seed"] = f"42:{split}:0:{attempt}:scene"
        return result

    monkeypatch.setattr(generator, "generate_source", sample)
    monkeypatch.setattr(generator, "build_annotation", annotation)
    root = tmp_path / "test-only"
    config = GenerationConfig(train=0, val=0, test=1, progress=False)
    summary = generator.generate_dataset(root, config)
    for split in ("train", "val"):
        assert (root / split).is_dir()
        assert len(BoardDataset(root, split)) == 0
        assert summary["splits"][split]["requested_boards"] == 0
        assert summary["splits"][split]["exported_boards"] == 0
    report = validate_dataset(root, level="images")
    assert report["valid"] and report["generation_report"]["status"] == "matched"
    assert report["splits"]["test"]["annotations_validated"] == 1
    assert report["splits"]["val"]["statistics"]["supervision"]["visible"]["proportions"]["hidden"] is None
    assert not any(item["split"] in ("train", "val") for item in report["warnings"])
    (root / "train").rmdir()
    assert not validate_dataset(root)["valid"]
    (root / "train").mkdir()
    (root / "test" / "000000" / "image.png").unlink()
    assert not validate_dataset(root)["valid"]


def test_destination_safety_and_config_interface(tmp_path):
    root = tmp_path / 'occupied'
    root.mkdir()
    (root / 'keep').write_text('keep')
    with pytest.raises(FileExistsError):
        generator.generate_dataset(root, _local_config())
    with pytest.raises(TypeError):
        generator.generate_dataset(tmp_path / 'invalid', 'smoke')
    assert (root / 'keep').read_text() == 'keep'


def test_cross_split_identity_is_retried(tmp_path, monkeypatch, record_v3):
    _, original = record_v3
    def sample(**kwargs):
        return Image.new('RGB', (187, 187)), {}, kwargs
    def annotation(image, annotations, provenance, *, split, sample_id, config_sha256, attempt):
        result = deepcopy(original)
        result.update(split=split, sample_id=sample_id, config_sha256=config_sha256)
        result['provenance']['attempt'] = attempt
        result['provenance']['attempt_seed'] = f'42:{split}:0:{attempt}:scene'
        if split == 'val' and attempt:
            result['source']['board_id'] = 'board-' + 'c' * 64
            result['source']['game_state_id'] = 'state-' + 'd' * 64
        return result
    monkeypatch.setattr(generator, 'generate_source', sample)
    monkeypatch.setattr(generator, 'build_annotation', annotation)
    config = GenerationConfig(train=1, val=1, test=0, progress=False)
    root = tmp_path / 'identity'
    summary = generator.generate_dataset(root, config)
    assert summary['splits']['val']['rejection_reasons'] == {'cross_split_board': 1}
    report = validate_dataset(root, level='metadata')
    assert report['valid'] and not report['identities']['board']['cross_split_overlaps']
