"""Desktop typeface assignments and preparation boundaries."""
import ast
from pathlib import Path

import pytest

from synthetic_scenes.desktop_rendering import fonts as desktop_fonts


def test_desktop_font_assignments():
    assert desktop_fonts.DESKTOP_FONT_FAMILIES == {
        'ui': 'Inter',
        'browser': 'Roboto',
        'document_editor': 'Carlito',
        'file_manager': 'Inter',
        'media_viewer': 'Inter',
        'spreadsheet': 'Carlito',
        'sudoku': 'Arimo',
        'terminal': 'JetBrains Mono',
    }


def test_desktop_font_uses_local_face_and_fresh_font(monkeypatch):
    calls = []
    face = object()
    monkeypatch.setattr(desktop_fonts, 'typeface_for',
                        lambda family, bold: calls.append((family, bold)) or face)
    from synthetic_scenes.minesweeper import fonts

    class Font:
        def __init__(self, selected, size):
            self.face = selected
            self.size = size

        def setHinting(self, hinting):
            self.hinting = hinting

        def setEmbeddedBitmaps(self, enabled):
            self.embedded_bitmaps = enabled

        def setSubpixel(self, enabled):
            self.subpixel = enabled

        def setBaselineSnap(self, enabled):
            self.baseline_snap = enabled

    monkeypatch.setattr(fonts.skia, 'Font', Font)
    first = desktop_fonts.desktop_font('browser', 13)
    second = desktop_fonts.desktop_font('document_editor', 17, bold=True)
    assert calls == [('Roboto', False), ('Carlito', True)]
    assert (first.face, first.size) == (face, 13)
    assert (second.face, second.size) == (face, 17)
    assert first is not second
    for font in (first, second):
        assert font.hinting == fonts.skia.FontHinting.kNone
        assert font.embedded_bitmaps is False
        assert font.subpixel is True
        assert font.baseline_snap is False






def test_unknown_or_missing_local_fonts_do_not_use_system_fallback(monkeypatch, tmp_path):
    from synthetic_scenes.minesweeper import fonts
    fonts.typeface_for.cache_clear()
    with pytest.raises(ValueError, match='Unknown local font'):
        fonts.typeface_for('Unlisted Font', False)
    monkeypatch.setattr(fonts, 'local_font_path', lambda family: tmp_path / 'missing')
    fonts._local_faces.cache_clear()
    with pytest.raises(FileNotFoundError, match='No upright font files'):
        fonts.typeface_for('Inter', False)
    fonts.typeface_for.cache_clear()
    fonts._local_faces.cache_clear()


def test_production_does_not_construct_implicit_fonts():
    root = Path(__file__).resolve().parents[1] / 'src' / 'synthetic_scenes'
    for path in root.rglob('*.py'):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr == 'Font' and node.args:
                assert path == root / 'minesweeper' / 'fonts.py', path
                assert not (isinstance(node.args[0], ast.Constant) and node.args[0].value is None), path
            assert node.func.attr != 'MakeFromName', path


def test_centered_media_text_measures_with_the_drawing_font(monkeypatch):
    from synthetic_scenes.desktop_rendering.applications import media_viewer

    calls = []
    class Font:
        def measureText(self, value):
            calls.append(('measure', value))
            return 20

    monkeypatch.setattr(media_viewer, 'desktop_font',
                        lambda component, size: calls.append(('font', component, size)) or Font())
    monkeypatch.setattr(media_viewer, '_text',
                        lambda canvas, value, x, y, size, color: calls.append(('draw', x, y, size)))
    media_viewer._center_text(None, 'Title', 50, 20, 12, '#000000')
    assert calls == [('font', 'media_viewer', 12), ('measure', 'Title'), ('draw', 40, 20, 12)]


def test_document_wrapping_measures_with_document_font(monkeypatch):
    from synthetic_scenes.desktop_rendering.applications import document_editor

    calls = []
    class Font:
        def measureText(self, value):
            return len(value) * 5

    monkeypatch.setattr(document_editor, 'desktop_font',
                        lambda component, size: calls.append(('font', component, size)) or Font())
    monkeypatch.setattr(document_editor, '_text',
                        lambda canvas, value, x, y, size, color: calls.append(('draw', value, y)))
    next_y = document_editor._paragraph(None, 'one two three', 0, 10, 40, size=12, line_height=20)
    assert calls == [('font', 'document_editor', 12), ('draw', 'one two', 10), ('draw', 'three', 30)]
    assert next_y == 50
