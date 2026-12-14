from dataclasses import replace
from types import SimpleNamespace

import pytest

from recognition_lab.capture.coordinate_verification import DisplayConfiguration, ScreenInfo, validate_primary_mapping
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


def test_verified_primary_retina_region_without_sampling(setup):
    mapping = validate_primary_mapping(*setup)
    assert (mapping.width, mapping.height, mapping.coordinates_verified) == (1200, 800, True)
    frame, _, _ = setup
    assert frame.mapping.to_desktop(200, 100) == (200, 100)


@pytest.mark.parametrize('change', ['identity', 'geometry', 'dpr'])
def test_display_changes_are_revalidated(setup, change):
    frame, display, size = setup
    validate_primary_mapping(frame, display, size)
    screen = display.screens[0]
    if change == 'identity':
        changed = replace(display, primary_identity=999)
    elif change == 'geometry':
        changed = replace(display, screens=(replace(screen, geometry=(0, 0, 1201, 800)),))
    else:
        changed = replace(display, screens=(replace(screen, dpr=1),))
    with pytest.raises(ValueError):
        validate_primary_mapping(frame, changed, size)


def test_unrelated_secondary_monitor_does_not_require_calibration(setup):
    frame, display, size = setup
    changed = replace(display, screens=display.screens + (ScreenInfo(2, 'secondary', (1200, 0, 800, 600), 1),))
    validate_primary_mapping(frame, changed, size)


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
        validate_primary_mapping(frame, display, size)


def test_mss_primary_provenance_is_supported_and_secondary_is_rejected(setup, monkeypatch):
    frame, display, size = setup
    monkeypatch.setattr(coordinate_verification.sys, 'platform', 'darwin')
    frame.capture = CaptureProvenance('MSS', dict(left=0, top=0, width=1200, height=800), (100, 50, 400, 300), True)
    validate_primary_mapping(frame, display, size)
    frame.capture.monitor['left'] = 1200
    with pytest.raises(ValueError, match='secondary or ambiguous'):
        validate_primary_mapping(frame, display, size)


@pytest.mark.parametrize('pixels', [(800, 300), (400, 600), (1200, 900), (400, 300)])
def test_qt_rejects_inconsistent_or_unsupported_scales(setup, pixels):
    frame, display, size = setup
    frame.mapping = replace(frame.mapping, pixel_width=pixels[0], pixel_height=pixels[1])
    frame.size = pixels
    with pytest.raises(ValueError, match='Screenshot scale'):
        validate_primary_mapping(frame, display, size)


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
    validate_primary_mapping(frame, display, size)


@pytest.mark.parametrize('high_resolution,pixels', [(True, (400, 300)), (False, (800, 600))])
def test_mss_macos_rejects_scale_incompatible_with_resolution_mode(setup, monkeypatch, high_resolution, pixels):
    frame, display, size = setup
    monkeypatch.setattr(coordinate_verification.sys, 'platform', 'darwin')
    frame.capture = CaptureProvenance('MSS', dict(left=0, top=0, width=1200, height=800),
                                      (100, 50, 400, 300), high_resolution)
    frame.mapping = replace(frame.mapping, pixel_width=pixels[0], pixel_height=pixels[1])
    frame.size = pixels
    with pytest.raises(ValueError, match='Screenshot scale'):
        validate_primary_mapping(frame, display, size)


def test_fractional_dpr_allows_pixel_rounding_on_each_axis(setup):
    frame, display, size = setup
    display = replace(display, screens=(replace(display.screens[0], dpr=1.25),))
    frame.capture = replace(frame.capture, region=(100, 50, 401, 301))
    frame.mapping = DesktopMapping(100, 50, 401, 301, 501, 377)
    frame.size = (501, 377)
    validate_primary_mapping(frame, display, size)
