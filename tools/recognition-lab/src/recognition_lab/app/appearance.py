"""Native system appearance and controlled explicit Qt palettes."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from ..viewer.toolbar import MacViewerTextStyle


def apply_appearance(widget_style, color_scheme, system_style):
    app = QApplication.instance()
    native = widget_style == 'system'
    # Avoid a transient platform palette and its notifications when OK reapplies
    # the explicit Fusion palette already installed by live preview.
    previous = getattr(app, '_recognition_lab_fusion_palette', None)
    if (not native and color_scheme in ('light', 'dark') and previous is not None
            and previous[0] == color_scheme and app.style().objectName().lower() == 'fusion'
            and app.palette() == previous[1]):
        return
    app._recognition_lab_fusion_palette = None
    style = system_style if native else 'Fusion'
    # Clear our palette before changing the style or requesting a scheme.
    app.setPalette(QPalette())
    hints = app.styleHints()
    if native and color_scheme in ('light', 'dark'):
        hints.setColorScheme(Qt.ColorScheme.Light if color_scheme == 'light'
                             else Qt.ColorScheme.Dark)
    else:
        hints.unsetColorScheme()
    if style.lower() == 'macos':
        if not isinstance(app.style(), MacViewerTextStyle):
            app.setStyle(MacViewerTextStyle(style))
    elif app.style().objectName().lower() != style.lower():
        app.setStyle(style)
    if native or color_scheme == 'system':
        return

    palette = app.style().standardPalette()
    if color_scheme == 'dark':
        colors = {'Window': '#353535', 'WindowText': '#f0f0f0', 'Base': '#232323',
                  'AlternateBase': '#353535', 'Text': '#f0f0f0', 'PlaceholderText': '#aaaaaa',
                  'Button': '#454545', 'ButtonText': '#f0f0f0', 'BrightText': '#ffffff',
                  'Highlight': '#3678b8', 'HighlightedText': '#ffffff',
                  'ToolTipBase': '#353535', 'ToolTipText': '#ffffff'}
        disabled = '#888888'
    else:
        colors = {'Window': '#efefef', 'WindowText': '#202020', 'Base': '#ffffff',
                  'AlternateBase': '#f3f3f3', 'Text': '#202020', 'PlaceholderText': '#737373',
                  'Button': '#efefef', 'ButtonText': '#202020', 'BrightText': '#ffffff',
                  'Highlight': '#3678b8', 'HighlightedText': '#ffffff',
                  'ToolTipBase': '#ffffff', 'ToolTipText': '#202020'}
        disabled = '#858585'
    for role, color in colors.items():
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(color))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text,
                 QPalette.ColorRole.ButtonText, QPalette.ColorRole.PlaceholderText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(disabled))
    app.setPalette(palette)
    app._recognition_lab_fusion_palette = (color_scheme, QPalette(app.palette()))
