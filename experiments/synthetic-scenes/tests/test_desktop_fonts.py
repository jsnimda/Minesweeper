"""Desktop typeface assignments and preparation boundaries."""
import ast
from pathlib import Path

import pytest

from synthetic_scenes.desktop_rendering import fonts as desktop_fonts
from synthetic_scenes.sampling.minesweeper import appearance_sampling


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
    monkeypatch.setattr(desktop_fonts.skia, 'Font', lambda selected, size: (selected, size, object()))
    first = desktop_fonts.desktop_font('browser', 13)
    second = desktop_fonts.desktop_font('document_editor', 17, bold=True)
    assert calls == [('Roboto', False), ('Carlito', True)]
    assert first[:2] == (face, 13) and second[:2] == (face, 17)
    assert first[2] is not second[2]


def test_desktop_preparation_without_boards(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(appearance_sampling.google_fonts, 'download', lambda: calls.append('download'))
    monkeypatch.setattr(appearance_sampling, '_family_weights', lambda family: (False, True))
    monkeypatch.setattr(appearance_sampling, 'local_font_path', lambda family: tmp_path)
    policy = appearance_sampling.resolve_appearance_policy()
    result = appearance_sampling.prepare_fonts(policy, [], desktop=True)
    assert calls == ['download']
    assert set(result['supported_bold']) == set(desktop_fonts.DESKTOP_FONT_FAMILIES.values())
    assert appearance_sampling.prepare_fonts(policy, [], desktop=False)['supported_bold'] == {}


def test_desktop_preparation_rejects_missing_weight(monkeypatch):
    monkeypatch.setattr(appearance_sampling.google_fonts, 'download', lambda: None)
    monkeypatch.setattr(appearance_sampling, '_family_weights', lambda family: (False,))
    with pytest.raises(ValueError, match='regular and bold'):
        appearance_sampling.prepare_fonts(appearance_sampling.resolve_appearance_policy(), [], desktop=True)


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
