from dataclasses import replace
from types import SimpleNamespace

import pytest

from recognition_lab.capture.coordinate_verification import CoordinateVerification, DisplayConfiguration, ScreenInfo
from recognition_lab.capture import coordinate_verification
from recognition_lab.capture.frame import CaptureProvenance
from recognition_lab.recognition.results import DesktopMapping


@pytest.fixture
def setup():
    monitor = object()
    display = DisplayConfiguration(id(monitor), (ScreenInfo(id(monitor), 'primary', (0, 0, 1200, 800), 2.0),))
    frame = SimpleNamespace(capture=CaptureProvenance('Qt', monitor, (100, 50, 400, 300), True),
                            mapping=DesktopMapping(100, 50, 400, 300, 800, 600), size=(800, 600))
    return frame, display, (1200, 800)


def sample(calibration, setup, point, mouse=None):
    frame, display, size = setup
    for _ in range(2):
        calibration.add_sample(frame, display, size, point, mouse or point, point)


def calibrated(setup):
    calibration = CoordinateVerification()
    calibration.begin(*setup)
    for point in ((100, 100), (1100, 100), (100, 700), (1100, 700)):
        sample(calibration, setup, point)
    return calibration


def test_verified_primary_retina_region(setup):
    calibration = calibrated(setup)
    mapping = calibration.verified_mapping(*setup)
    assert (mapping.width, mapping.height, mapping.coordinates_verified) == (1200, 800, True)
    assert 'Verified' in calibration.status


def test_requires_stable_samples_in_all_outer_quadrants(setup):
    calibration = CoordinateVerification()
    calibration.begin(*setup)
    for point in ((100, 100), (1100, 100), (100, 700), (600, 400)):
        sample(calibration, setup, point)
    with pytest.raises(ValueError, match='Insufficient'):
        calibration.verified_mapping(*setup)
    frame, display, size = setup
    calibration.add_sample(frame, display, size, (1100, 700), (1100, 700), (1100, 700))
    with pytest.raises(ValueError, match='Insufficient'):
        calibration.verified_mapping(*setup)
    calibration.add_sample(frame, display, size, (1100, 700), (1100, 700), (1100, 700))
    calibration.verified_mapping(*setup)


def test_coordinate_disagreement_invalidates(setup):
    calibration = CoordinateVerification()
    calibration.begin(*setup)
    with pytest.raises(ValueError, match='disagree'):
        sample(calibration, setup, (100, 100), (103, 100))
    with pytest.raises(ValueError, match='disagree'):
        calibration.verified_mapping(*setup)


@pytest.mark.parametrize('change', ['identity', 'geometry', 'dpr', 'configuration'])
def test_display_change_invalidates_calibration(setup, change):
    calibration = calibrated(setup)
    frame, display, size = setup
    screen = display.screens[0]
    if change == 'identity':
        changed = replace(display, primary_identity=999)
    elif change == 'geometry':
        changed = replace(display, screens=(replace(screen, geometry=(0, 0, 1201, 800)),))
    elif change == 'dpr':
        changed = replace(display, screens=(replace(screen, dpr=1),))
    else:
        changed = replace(display, screens=display.screens + (ScreenInfo(2, 'secondary', (1200, 0, 800, 600), 1),))
    with pytest.raises(ValueError, match='configuration changed'):
        calibration.verified_mapping(frame, changed, size)
    assert not calibration.samples


@pytest.mark.parametrize('problem', ['secondary', 'dimensions', 'origin', 'bounds', 'ambiguous', 'missing'])
def test_rejects_invalid_capture_or_display(setup, problem):
    frame, display, size = setup
    if problem == 'secondary':
        frame.capture = replace(frame.capture, monitor=object())
    elif problem == 'dimensions':
        size = (2400, 1600)
    elif problem == 'origin':
        display = replace(display, screens=(replace(display.screens[0], geometry=(-1, 0, 1200, 800)),))
    elif problem == 'bounds':
        frame.mapping = replace(frame.mapping, origin_x=101)
    elif problem == 'ambiguous':
        display = replace(display, screens=display.screens + (ScreenInfo(2, 'duplicate', (0, 0, 1200, 800), 1),))
    else:
        frame.capture = None
    with pytest.raises(ValueError):
        CoordinateVerification().begin(frame, display, size)


def test_mss_primary_provenance_is_supported_and_secondary_is_rejected(setup, monkeypatch):
    frame, display, size = setup
    monkeypatch.setattr(coordinate_verification.sys, 'platform', 'darwin')
    frame.capture = CaptureProvenance('MSS', dict(left=0, top=0, width=1200, height=800), (100, 50, 400, 300), True)
    calibrated((frame, display, size)).verified_mapping(frame, display, size)
    frame.capture.monitor['left'] = 1200
    with pytest.raises(ValueError, match='secondary or ambiguous'):
        CoordinateVerification().begin(frame, display, size)


@pytest.mark.parametrize('pixels', [(800, 300), (400, 600), (1200, 900), (400, 300)])
def test_qt_rejects_inconsistent_or_unsupported_scales(setup, pixels):
    frame, display, size = setup
    frame.mapping = replace(frame.mapping, pixel_width=pixels[0], pixel_height=pixels[1])
    frame.size = pixels
    with pytest.raises(ValueError, match='Screenshot scale'):
        CoordinateVerification().begin(frame, display, size)


@pytest.mark.parametrize('backend,high_resolution,platform,pixels', [
    ('Qt', True, 'darwin', (800, 600)),
    ('Qt', False, 'darwin', (800, 600)),
    ('MSS', True, 'darwin', (800, 600)),
    ('MSS', False, 'darwin', (400, 300)),
    ('MSS', True, 'linux', (400, 300)),
    ('MSS', False, 'linux', (400, 300)),
])
def test_supported_capture_scales(setup, monkeypatch, backend, high_resolution, platform, pixels):
    frame, display, size = setup
    monkeypatch.setattr(coordinate_verification.sys, 'platform', platform)
    monitor = frame.capture.monitor if backend == 'Qt' else dict(left=0, top=0, width=1200, height=800)
    frame.capture = CaptureProvenance(backend, monitor, (100, 50, 400, 300), high_resolution)
    frame.mapping = replace(frame.mapping, pixel_width=pixels[0], pixel_height=pixels[1])
    frame.size = pixels
    calibrated((frame, display, size)).verified_mapping(frame, display, size)


@pytest.mark.parametrize('high_resolution,pixels', [(True, (400, 300)), (False, (800, 600))])
def test_mss_macos_rejects_scale_incompatible_with_resolution_mode(setup, monkeypatch, high_resolution, pixels):
    frame, display, size = setup
    monkeypatch.setattr(coordinate_verification.sys, 'platform', 'darwin')
    frame.capture = CaptureProvenance('MSS', dict(left=0, top=0, width=1200, height=800),
                                      (100, 50, 400, 300), high_resolution)
    frame.mapping = replace(frame.mapping, pixel_width=pixels[0], pixel_height=pixels[1])
    frame.size = pixels
    with pytest.raises(ValueError, match='Screenshot scale'):
        CoordinateVerification().begin(frame, display, size)


def test_fractional_dpr_allows_pixel_rounding_on_each_axis(setup):
    frame, display, size = setup
    display = replace(display, screens=(replace(display.screens[0], dpr=1.25),))
    frame.capture = replace(frame.capture, region=(100, 50, 401, 301))
    frame.mapping = DesktopMapping(100, 50, 401, 301, 501, 377)
    frame.size = (501, 377)
    calibrated((frame, display, size)).verified_mapping(frame, display, size)
