"""Validation of saved grid-detection datasets."""
import json
import math
from itertools import combinations
from pathlib import Path

import yaml

from grid_detection.dataset.yolo import YOLO_CLASSES

SPLITS = ("train", "val", "test")
SUPPORTED_REVISIONS = (7, 8, 9, 10, 11, 12, 13)


def validate_saved_dataset(root):
    """Check saved dataset identity and class compatibility without scanning images."""
    root = Path(root).resolve()
    if (root / "_INCOMPLETE").exists():
        raise ValueError("dataset generation is incomplete")
    for name in ("config.json", "data.yaml", "manifest.jsonl", "statistics.json"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    config = json.loads((root / "config.json").read_text())
    revision = config.get("generator_revision")
    if type(revision) is not int or revision not in SUPPORTED_REVISIONS:
        raise ValueError("Unsupported generator_revision")
    if revision in (8, 9, 10, 11, 12, 13):
        from .config_identity import LEGACY_POLICY_FIELDS, POLICY_FIELDS, saved_fingerprint
        digest = config.get("config_sha256")
        valid = (set(POLICY_FIELDS) <= config.keys()
                 and digest == saved_fingerprint(config, POLICY_FIELDS))
        if revision == 8 and not valid and set(LEGACY_POLICY_FIELDS) <= config.keys():
            valid = digest == saved_fingerprint(config, LEGACY_POLICY_FIELDS)
        if not valid:
            raise ValueError("Invalid detection config_sha256")
    for key, expected in {"experiment": "grid-detection",
                          "status": "complete", "classes": list(YOLO_CLASSES)}.items():
        if config.get(key) != expected:
            raise ValueError(f"{root / 'config.json'}: {key} expected {expected!r}, got {config.get(key)!r}")
    if tuple(YOLO_CLASSES) != ("game_region", "grid", "mine_counter", "reset_button", "timer"):
        raise ValueError("Unexpected production class order")
    data = yaml.safe_load((root / "data.yaml").read_text())
    if not isinstance(data, dict) or data.get("names") != dict(enumerate(YOLO_CLASSES)):
        raise ValueError("Unexpected data.yaml class order")
    return config


def validate_descriptor_path(root, *, require_local_path=True):
    """Ensure YOLO will use this dataset and its expected split directories."""
    root = Path(root).resolve()
    data = yaml.safe_load((root / "data.yaml").read_text())
    path = data.get("path")
    if require_local_path and (not isinstance(path, str) or not Path(path).is_absolute() or Path(path).resolve() != root):
        raise ValueError(f"data.yaml must contain the local absolute dataset path {root}; if transferred, update its path manually before continuing")
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    test_only = config.get('train') == 0 and config.get('val') == 0 and config.get('test', 0) > 0
    required = ('train', 'val', 'test') if config.get('test', 0) else ('train', 'val')
    for split in required:
        allowed = {f"images/{split}"}
        if test_only and split in ('train', 'val'):
            allowed.add('images/test')
        if data.get(split) not in allowed:
            raise ValueError(f"Invalid {split} path in data.yaml")
    if 'test' in data and data['test'] != 'images/test':
        raise ValueError('Invalid test path in data.yaml')


def validate_dataset(root, *, require_training=False, require_local_path=True):
    """Check dataset integrity, annotations, statistics and YOLO paths."""
    root = Path(root).resolve()
    config = validate_saved_dataset(root)
    if require_local_path:
        validate_descriptor_path(root)
    else:
        validate_descriptor_path(root, require_local_path=False)
    if require_training and any(type(config.get(split)) is not int or config[split] <= 0 for split in ('train', 'val')):
        raise ValueError('Training requires nonempty train and validation splits')
    splits = SPLITS
    stems, seen, identities = {}, {}, {}
    for split in splits:
        images = {p.stem for p in (root / "images" / split).glob("*.png")}
        labels = {p.stem for p in (root / "labels" / split).glob("*.txt")}
        count = config.get(split)
        if type(count) is not int or count < 0 or images != labels or len(images) != count:
            raise ValueError(f"Invalid {split} image/label pairing or saved count")
        stems[split], seen[split], identities[split] = images, set(), set()
    records = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines() if line.strip()]
    for record in records:
        split = record.get("split")
        if split not in splits:
            raise ValueError(f"Invalid manifest split: {split!r}")
        image, label = root / record["image"], root / record["label"]
        stem = image.stem
        if (image != root / "images" / split / f"{stem}.png" or label != root / "labels" / split / f"{stem}.txt"
                or stem not in stems[split] or stem in seen[split]):
            raise ValueError(f"Invalid or duplicate manifest entry: {record}")
        seen[split].add(stem)
        identities[split].update(record["board_ids"])
        lines = label.read_text().splitlines()
        if not record["board_ids"] and lines:
            raise ValueError(f"Negative scene has labels: {label}")
        for row in lines:
            fields = row.split()
            if len(fields) != 5 or fields[0] not in {str(i) for i in range(len(YOLO_CLASSES))}:
                raise ValueError(f"Invalid YOLO annotation: {label}: {row}")
            x, y, w, h = map(float, fields[1:])
            if (not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0
                    or x-w/2 < -1e-7 or y-h/2 < -1e-7 or x+w/2 > 1+1e-7 or y+h/2 > 1+1e-7):
                raise ValueError(f"Invalid YOLO box: {label}: {row}")
    for split in splits:
        if seen[split] != stems[split]:
            raise ValueError(f"Incomplete manifest coverage: {split}")
    for a, b in combinations(splits, 2):
        if identities[a] & identities[b]:
            raise ValueError(f"Board identities overlap: {a} / {b}")
    statistics = json.loads((root / "statistics.json").read_text())
    unavailable = []
    def optional_check(label, value):
        if value is None:
            unavailable.append(label)
        if value is False:
            raise ValueError(f"Integrity failure: {label}")

    for split in splits:
        actual = len(seen[split])
        accepted = statistics.get("accepted", {}).get("splits", {}).get(split, {}).get("totals", {}).get("images")
        optional_check(f"{split} accepted images", accepted == actual if accepted is not None else None)
        legacy = statistics.get(split, {}).get("counts", {})
        optional_check(f"{split} statistics scenes", legacy["scenes"] == actual if "scenes" in legacy else None)
        attempt = statistics.get("attempts", {}).get("splits", {}).get(split)
        if attempt and all(k in attempt for k in ("attempted", "accepted", "rejected")):
            ok = attempt["attempted"] == attempt["accepted"] + attempt["rejected"] and attempt["accepted"] == actual
            if "retries" in legacy: ok = ok and legacy["retries"] == attempt["rejected"]
            optional_check(f"{split} attempt counts", ok)
        else:
            optional_check(f"{split} attempt counts", None)
    accepted_all = statistics.get("accepted", {}).get("overall", {}).get("totals", {}).get("images")
    optional_check("overall accepted images", accepted_all == len(records) if accepted_all is not None else None)
    attempt_all = statistics.get("attempts", {}).get("overall")
    if attempt_all and all(k in attempt_all for k in ("attempted", "accepted", "rejected")):
        optional_check("overall attempt counts", attempt_all["attempted"] == attempt_all["accepted"] + attempt_all["rejected"] and attempt_all["accepted"] == len(records))
    else:
        optional_check("overall attempt counts", None)
    print("Dataset validation passed." + (" Unavailable checks: " + ", ".join(unavailable) if unavailable else ""))
    return config, records


def validate_training_dataset(root):
    """Validate a dataset and require samples in both training splits."""
    return validate_dataset(root, require_training=True)
