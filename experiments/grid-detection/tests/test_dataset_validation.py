import json

import pytest
import yaml

from grid_detection.dataset.validation import (
    validate_dataset,
    validate_descriptor_path,
    validate_saved_dataset,
    validate_training_dataset,
)
from grid_detection.dataset.yolo import YOLO_CLASSES


@pytest.fixture
def dataset(tmp_path):
    config = dict(experiment="grid-detection", generator_revision=7, status="complete",
                  classes=list(YOLO_CLASSES), train=1, val=1, test=1)
    (tmp_path / "config.json").write_text(json.dumps(config))
    descriptor = dict(path=str(tmp_path), names=dict(enumerate(YOLO_CLASSES)),
                      **{s: f"images/{s}" for s in ("train", "val", "test")})
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(descriptor))
    records = []
    for split in ("train", "val", "test"):
        for kind, suffix in (("images", "png"), ("labels", "txt")):
            directory = tmp_path / kind / split
            directory.mkdir(parents=True)
            (directory / f"scene.{suffix}").write_text("" if kind == "images" else "0 0.5 0.5 0.2 0.2\n")
        records.append(dict(split=split, image=f"images/{split}/scene.png",
                            label=f"labels/{split}/scene.txt", board_ids=[split]))
    (tmp_path / "manifest.jsonl").write_text(''.join(json.dumps(r) + '\n' for r in records))
    (tmp_path / "statistics.json").write_text(json.dumps({"accepted": {"overall": {"totals": {"images": 3}}}}))
    return tmp_path


def test_valid_dataset_and_lightweight_check(dataset):
    assert validate_saved_dataset(dataset)["status"] == "complete"
    assert len(validate_training_dataset(dataset)[1]) == 3
    (dataset / "labels/train/scene.txt").unlink()
    assert validate_saved_dataset(dataset)["train"] == 1
    with pytest.raises(ValueError, match="pairing"):
        validate_training_dataset(dataset)


def test_relocated_inspection_keeps_descriptor_and_enforces_splits(dataset):
    path = dataset / 'data.yaml'
    descriptor = yaml.safe_load(path.read_text())
    descriptor['path'] = '/old-machine/dataset'
    path.write_text(yaml.safe_dump(descriptor))
    original = path.read_text()
    validate_dataset(dataset, require_local_path=False)
    assert path.read_text() == original
    with pytest.raises(ValueError, match='local absolute dataset path'):
        validate_training_dataset(dataset)
    descriptor['val'] = 'images/train'
    path.write_text(yaml.safe_dump(descriptor))
    with pytest.raises(ValueError, match='val path'):
        validate_dataset(dataset, require_local_path=False)


def test_empty_test_split_can_be_omitted_from_descriptor(dataset):
    config_path = dataset / 'config.json'
    config = json.loads(config_path.read_text())
    config['test'] = 0
    config_path.write_text(json.dumps(config))
    descriptor_path = dataset / 'data.yaml'
    descriptor = yaml.safe_load(descriptor_path.read_text())
    del descriptor['test']
    descriptor_path.write_text(yaml.safe_dump(descriptor))
    for kind, suffix in (('images', 'png'), ('labels', 'txt')):
        (dataset / kind / 'test' / f'scene.{suffix}').unlink()
    manifest = dataset / 'manifest.jsonl'
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    manifest.write_text(''.join(json.dumps(item) + '\n' for item in records if item['split'] != 'test'))
    (dataset / 'statistics.json').write_text('{}')
    assert len(validate_training_dataset(dataset)[1]) == 2
    config['test'] = 1
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='test path'):
        validate_descriptor_path(dataset)


@pytest.mark.parametrize('legacy', [False, True])
def test_revision_eight_fingerprint_compatibility(dataset, legacy):
    from grid_detection.dataset.config_identity import LEGACY_POLICY_FIELDS, POLICY_FIELDS, saved_fingerprint
    path = dataset / 'config.json'
    config = json.loads(path.read_text())
    config.update(generator_revision=8, seed=42, png_compression=1, augment=True,
                  max_attempts=3, scene_details=False, sampling_scope={'scale': {'1.0': 1}},
                  source_policy={'mode': 'test'}, workers=2, progress=False)
    fields = LEGACY_POLICY_FIELDS if legacy else POLICY_FIELDS
    config['config_sha256'] = saved_fingerprint(config, fields)
    path.write_text(json.dumps(config))
    validate_saved_dataset(dataset)
    if not legacy:
        config.update(workers=4, progress=True, png_compression=9, png_encoder='fpng', dataset_name='renamed')
        path.write_text(json.dumps(config))
        validate_saved_dataset(dataset)
    config['seed'] = 43
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='config_sha256'):
        validate_saved_dataset(dataset)


@pytest.mark.parametrize("key,value", [("experiment", "other"), ("generator_revision", 6), ("generator_revision", 14),
                                       ("status", "generating"), ("classes", [])])
def test_identity_rejected(dataset, key, value):
    path = dataset / "config.json"
    config = json.loads(path.read_text())
    config[key] = value
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=key):
        validate_saved_dataset(dataset)


def test_required_files_and_descriptor_compatibility(dataset):
    (dataset / "statistics.json").unlink()
    with pytest.raises(FileNotFoundError):
        validate_saved_dataset(dataset)
    (dataset / "statistics.json").write_text('{}')
    path = dataset / "data.yaml"
    descriptor = yaml.safe_load(path.read_text())
    descriptor["path"] = "/old/location"
    path.write_text(yaml.safe_dump(descriptor))
    validate_saved_dataset(dataset)
    with pytest.raises(ValueError, match="absolute dataset path"):
        validate_descriptor_path(dataset)
    descriptor["names"][0] = "wrong"
    path.write_text(yaml.safe_dump(descriptor))
    with pytest.raises(ValueError, match="class order"):
        validate_saved_dataset(dataset)


@pytest.mark.parametrize("damage,match", [("annotation", "YOLO box"), ("negative", "Negative scene"),
                                           ("coverage", "manifest coverage"), ("identity", "identities overlap"),
                                           ("statistics", "accepted images")])
def test_comprehensive_checks(dataset, damage, match):
    manifest = dataset / "manifest.jsonl"
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    if damage == "annotation":
        (dataset / "labels/train/scene.txt").write_text("0 0.9 0.5 0.4 0.2\n")
    elif damage == "negative":
        records[0]["board_ids"] = []
    elif damage == "coverage":
        records.pop()
    elif damage == "identity":
        records[1]["board_ids"] = records[0]["board_ids"]
    else:
        (dataset / "statistics.json").write_text('{"accepted": {"overall": {"totals": {"images": 2}}}}')
    manifest.write_text(''.join(json.dumps(r) + '\n' for r in records))
    with pytest.raises(ValueError, match=match):
        validate_training_dataset(dataset)


def test_test_only_descriptor_and_training_rejection(dataset):
    from grid_detection.dataset.yolo import write_yolo_config
    path = dataset / 'config.json'
    config = json.loads(path.read_text())
    config.update(train=0, val=0, test=1)
    path.write_text(json.dumps(config))
    write_yolo_config(dataset, test=True, test_only=True)
    descriptor = yaml.safe_load((dataset / 'data.yaml').read_text())
    assert descriptor['train'] == descriptor['val'] == descriptor['test'] == 'images/test'
    validate_saved_dataset(dataset)
    validate_descriptor_path(dataset)
    for split in ('train', 'val'):
        (dataset / 'images' / split / 'scene.png').unlink()
        (dataset / 'labels' / split / 'scene.txt').unlink()
    manifest = dataset / 'manifest.jsonl'
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    manifest.write_text(''.join(json.dumps(record) + '\n' for record in records if record['split'] == 'test'))
    (dataset / 'statistics.json').write_text('{}')
    assert len(validate_dataset(dataset)[1]) == 1
    with pytest.raises(ValueError, match='nonempty train and validation'):
        validate_training_dataset(dataset)
    # Descriptors made before test-only support retain their original paths.
    write_yolo_config(dataset, test=True)
    validate_descriptor_path(dataset)


def test_descriptor_rejects_placeholder_for_non_test_only(dataset):
    from grid_detection.dataset.yolo import write_yolo_config
    write_yolo_config(dataset, test=True, test_only=True)
    with pytest.raises(ValueError, match='train path'):
        validate_descriptor_path(dataset)


def test_load_relocated_run_end_to_end(dataset):
    import shutil
    from grid_detection.training import load_saved_run
    from grid_detection.evaluation import load_evaluation_run

    data_dir = dataset / 'datasets'
    local = data_dir / 'relocated'
    local.mkdir(parents=True)
    for name in ('config.json', 'data.yaml', 'manifest.jsonl', 'statistics.json', 'images', 'labels'):
        shutil.move(str(dataset / name), str(local / name))
    config = json.loads((local / 'config.json').read_text())
    descriptor = yaml.safe_load((local / 'data.yaml').read_text())
    descriptor['path'] = '/old-machine/relocated'
    (local / 'data.yaml').write_text(yaml.safe_dump(descriptor))
    original = (local / 'data.yaml').read_bytes()
    runs = dataset / 'runs'
    run_dir = runs / 'chosen'
    run_dir.mkdir(parents=True)
    metadata = {'dataset_name': 'relocated', 'dataset_path': '/old-machine/relocated', 'dataset_config': config}
    (run_dir / 'experiment.json').write_text(json.dumps(metadata))
    (run_dir / 'args.yaml').write_text('imgsz: 640\nbatch: 4\n')
    (run_dir / 'results.csv').write_text('epoch,time\n1,10\n')
    run = load_saved_run(runs, 'chosen', data_dir=data_dir)
    assert run.dataset_root == local.resolve()
    assert len(run.records) == 3 and run.performance is None
    assert (local / 'data.yaml').read_bytes() == original
    with pytest.raises(ValueError, match='local absolute dataset path'):
        validate_training_dataset(local)
    with pytest.raises(ValueError, match='local absolute dataset path'):
        load_evaluation_run(runs, 'chosen', dataset_root=local)
    metadata['dataset_config']['train'] = 99
    (run_dir / 'experiment.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='configuration differs'):
        load_saved_run(runs, 'chosen', data_dir=data_dir)
    metadata['dataset_config'] = config
    (run_dir / 'experiment.json').write_text(json.dumps(metadata))
    descriptor['val'] = 'images/train'
    (local / 'data.yaml').write_text(yaml.safe_dump(descriptor))
    with pytest.raises(ValueError, match='val path'):
        load_saved_run(runs, 'chosen', data_dir=data_dir)


def test_revision_nine_fingerprint_uses_saved_policy(dataset):
    from grid_detection.dataset.config_identity import POLICY_FIELDS, saved_fingerprint
    from grid_detection.dataset.sampling_config import DetectionSamplingConfig
    path = dataset / 'config.json'
    config = json.loads(path.read_text())
    config.update(generator_revision=9, seed=42, png_compression=1, augment=True, max_attempts=20,
                  scene_details=False, sampling_scope=DetectionSamplingConfig().to_dict(), source_policy={})
    config['config_sha256'] = saved_fingerprint(config, POLICY_FIELDS)
    path.write_text(json.dumps(config))
    assert validate_saved_dataset(dataset)['sampling_scope'] == json.loads(json.dumps(config['sampling_scope']))
    config['sampling_scope']['scene_mode']['game'] = 99
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='config_sha256'):
        validate_saved_dataset(dataset)


def test_historical_grid_only_sample_remains_readable(dataset):
    path = dataset / 'manifest.jsonl'
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]['scene_mode'] = 'grid'
    path.write_text(''.join(json.dumps(record) + '\n' for record in records))
    config, loaded = validate_dataset(dataset)
    assert config['generator_revision'] == 7 and loaded[0]['scene_mode'] == 'grid'


@pytest.mark.parametrize('revision', [10, 11, 12, 13])
def test_revision_ten_fingerprint_includes_annotation_policy(dataset, revision):
    from grid_detection.dataset.config_identity import POLICY_FIELDS, saved_fingerprint
    from grid_detection.dataset.sampling_config import DetectionSamplingConfig
    path = dataset / 'config.json'
    config = json.loads(path.read_text())
    config.update(generator_revision=revision, seed=42, png_compression=1, augment=True, max_attempts=20,
                  scene_details=False, sampling_scope=DetectionSamplingConfig().to_dict(),
                  source_policy={'game_region_annotation': 'classic_full_structural_frame_other_styles_grid_counter_timer_union'})
    config['config_sha256'] = saved_fingerprint(config, POLICY_FIELDS)
    path.write_text(json.dumps(config))
    assert validate_saved_dataset(dataset)['source_policy'] == config['source_policy']
    config['source_policy']['game_region_annotation'] = 'historical_full_raster'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='config_sha256'):
        validate_saved_dataset(dataset)


def test_revision_changes_fingerprint():
    from grid_detection.dataset.config_identity import POLICY_FIELDS, saved_fingerprint
    config = {field: None for field in POLICY_FIELDS}
    config['generator_revision'] = 10
    historical = saved_fingerprint(config, POLICY_FIELDS)
    config['generator_revision'] = 11
    assert saved_fingerprint(config, POLICY_FIELDS) != historical
    config['generator_revision'] = 10
    assert saved_fingerprint(config, POLICY_FIELDS) == historical
