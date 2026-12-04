"""Local typefaces used by desktop shells and application content."""

import skia

from ..minesweeper.fonts import typeface_for


DESKTOP_FONT_FAMILIES = {
    'ui': 'Inter',
    'browser': 'Roboto',
    'document_editor': 'Carlito',
    'file_manager': 'Inter',
    'media_viewer': 'Inter',
    'spreadsheet': 'Carlito',
    'sudoku': 'Arimo',
    'terminal': 'JetBrains Mono',
}


def desktop_font(component, size, *, bold=False):
    """Create a font using a cached local typeface and a fresh Skia Font."""
    family = DESKTOP_FONT_FAMILIES[component]
    return skia.Font(typeface_for(family, bold), size)
