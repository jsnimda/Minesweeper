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


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.usefixtures('prepared_fonts')
def test_desktop_capture_exports_component_union(style):
    from synthetic_scenes.augmentation import augment_scene
    from synthetic_scenes.desktop_rendering.generic_window import window_geometry
    from synthetic_scenes.minesweeper.geometry import measure_game_region
    from synthetic_scenes.render import render_scene
    from grid_detection.dataset.yolo import YOLO_CLASSES, yolo_lines

    request = {'mode': 'desktop', 'seed': 5,
               'screen': {'width': 801, 'height': 601, 'scale': 1.25},
               'desktop': {'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'},
               'wallpaper': {'category': 'procedural', 'seed': 9},
               'windows': [{'type': 'minesweeper', 'content': {
                   'rows': 4, 'columns': 5, 'mine_count': 2, 'status': 'new', 'progress': 0., 'seed': 10,
                   'appearance': {'style': style, 'cell_size': 20, 'zoom': 1., 'region_padding_scale': 1.5}}}]}
    image, _, annotations = render_scene(request, details=('scene', 'cell'))
    board = annotations['boards'][0]
    boxes = board['boxes']
    if style == 'classic':
        content = measure_game_region(4, 5, style, board['resolved_cell_size'], 1.25,
                                      remaining=2, region_padding_scale=1.5)
        window, offset = window_geometry(content, style='modern', scale=1.25)
        x, y, right, bottom = board['window_box']
        assert (right - x, bottom - y) == window
        expected = (x + offset[0], y + offset[1], x + offset[0] + content[0], y + offset[1] + content[1])
    else:
        components = [boxes[name] for name in ('grid', 'mine_counter', 'timer')]
        expected = tuple((min if i < 2 else max)(box[i] for box in components) for i in range(4))
    assert boxes['game_region'] == expected
    output, resized = augment_scene(image, annotations, resize_factor=.65)
    sx, sy = output.width / image.width, output.height / image.height
    labels = yolo_lines(resized)
    assert len(labels) == len(boxes)
    for line in labels:
        fields = line.split()
        name = YOLO_CLASSES[int(fields[0])]
        original = boxes[name]
        scaled = tuple(v * (sx if i % 2 == 0 else sy) for i, v in enumerate(original))
        assert resized['boards'][0]['boxes'][name] == pytest.approx(scaled)
        x, y, right, bottom = scaled
        assert [float(v) for v in fields[1:]] == pytest.approx(
            [(x + right) / (2 * output.width), (y + bottom) / (2 * output.height),
             (right - x) / output.width, (bottom - y) / output.height], abs=1e-8)
