"""Capture uses the shared policy and one draw per scene."""
import pytest
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.policies.capture import CapturePolicy
from grid_detection.dataset.sampling_config import DetectionSamplingConfig
from grid_detection.dataset.sampler import resolve_sampling


def test_capture_defaults_and_customization():
    capture = CapturePolicy(resize_probability=1, resize_range=(0.5, 0.5), blur_weights={0: 1})
    policy = SamplingPolicy(capture=capture)
    assert resolve_sampling(policy).policy.capture == capture
    assert DetectionSamplingConfig().policy.capture == CapturePolicy()


@pytest.mark.parametrize('options', [dict(resize_range=(0, 1)), dict(blur_weights={-1: 1}),
                                     dict(resampling_weights={'unknown': 1}), dict(resize_probability=True)])
def test_invalid_capture_rejected(options):
    with pytest.raises(ValueError):
        CapturePolicy(**options)


def test_capture_transforms_yolo_supervision_without_rounding():
    from PIL import Image
    from synthetic_scenes.augmentation import augment_scene
    from grid_detection.dataset.yolo import YOLO_CLASSES, yolo_lines
    image = Image.new('RGB', (101, 77))
    boxes = {'game_region': (1.5, 2.5, 100., 76.), 'grid': (10.5, 15.25, 90.5, 70.25),
             'mine_counter': (12., 3., 22., 10.), 'reset_button': (40., 3., 50., 10.),
             'timer': (72., 3., 82., 10.)}
    annotations = {'size': image.size, 'boards': [{'boxes': boxes}]}
    output, transformed = augment_scene(image, annotations, resize_factor=.65)
    sx, sy = output.width / image.width, output.height / image.height
    for name, box in boxes.items():
        assert transformed['boards'][0]['boxes'][name] == pytest.approx(
            tuple(value * (sx if i % 2 == 0 else sy) for i, value in enumerate(box)))
    labels = yolo_lines(transformed)
    assert [int(line.split()[0]) for line in labels] == list(range(len(YOLO_CLASSES)))
    assert labels == yolo_lines(annotations)
    assert yolo_lines({'size': image.size, 'boards': []}) == []
