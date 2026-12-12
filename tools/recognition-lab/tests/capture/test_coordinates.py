import pytest
from recognition_lab.recognition.results import DesktopMapping


def test_retina_coordinates():
    mapping = DesktopMapping(-1200, 100, 1200, 800, 2400, 1600)
    assert mapping.to_desktop(1200, 800) == (-600, 500)
    mapping = DesktopMapping(100, -800, 900, 600, 1350, 1200)
    assert mapping.to_desktop(675, 600) == (550, -500)


def test_capture_region_bounds():
    from recognition_lab.recognition.results import validate_region
    assert validate_region(None, 100, 80) == (0, 0, 100, 80)
    assert validate_region((10, 20, 90, 60), 100, 80) == (10, 20, 90, 60)
    for region in [(0, 0, 0, 1), (-1, 0, 1, 1), (99, 0, 2, 1), (0, 79, 1, 2)]:
        with pytest.raises(ValueError): validate_region(region, 100, 80)
