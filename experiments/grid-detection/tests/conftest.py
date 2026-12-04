"""Font fixtures for tests that sample or render synthetic boards."""
import pytest


@pytest.fixture
def font_faces():
    """Provide face availability for sampling tests without reading font assets."""
    from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
    return {
        family: (False, True)
        for categories in FONT_FAMILIES.values()
        for families in categories.values()
        for family in families
    }


@pytest.fixture(scope="session")
def prepared_fonts():
    """Prepare real fonts once for tests that render sampled appearances."""
    from synthetic_scenes.assets.fonts.google import download
    download()
