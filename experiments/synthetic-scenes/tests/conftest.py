"""Shared preparation for rendering tests that need local fonts."""
import pytest


@pytest.fixture(scope='session')
def prepared_fonts():
    from synthetic_scenes.assets.fonts.google import download
    download()
