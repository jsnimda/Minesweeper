"""Dock layout, temporary focus mode and application-local workspace persistence."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMainWindow


# The three former right-side docks are represented by one dock in this version.
_STATE_VERSION = 3


def _set_bottom_corners(window):
    # Let Diagnostics (including the timeline) span beneath both side docks.
    window.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.BottomDockWidgetArea)
    window.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.BottomDockWidgetArea)


def _set_default_dock_sizes(window, explorer, inspection, diagnostics):
    window.resizeDocks([explorer, inspection], [250, 320], Qt.Orientation.Horizontal)
    window.resizeDocks([diagnostics], [125], Qt.Orientation.Vertical)


class WorkspaceController:
    @staticmethod
    def initialize_docks(window: QMainWindow, explorer, inspection, diagnostics):
        """Apply the initial sizing before the menus and main toolbar are built."""
        _set_bottom_corners(window)
        _set_default_dock_sizes(window, explorer, inspection, diagnostics)

    def __init__(self, window: QMainWindow, explorer, inspection, diagnostics, toolbar,
                 focus_action, settings, restore_enabled, update_action_states):
        self.window = window
        self.docks = (explorer, inspection, diagnostics)
        self.toolbar = toolbar
        self.focus_action = focus_action
        self.settings = settings
        self.restore_enabled = restore_enabled
        self.update_action_states = update_action_states
        self._focus_state = None
        self._focus_inspection_tab = None
        self._focus_dock_actions_enabled = ()

    @property
    def focus_active(self):
        return self._focus_state is not None

    def restore_workspace(self):
        if not self.restore_enabled():
            return
        geometry = self.settings.value('workspace/geometry')
        state = self.settings.value('workspace/state')
        if geometry is not None:
            try:
                self.window.restoreGeometry(geometry)
            except (TypeError, ValueError):
                pass
        if state is not None:
            try:
                restored = self.window.restoreState(state, _STATE_VERSION)
            except (TypeError, ValueError):
                restored = False
            if restored:
                # Keep Diagnostics full-width after Qt restores the saved corners.
                _set_bottom_corners(self.window)
                tab = self.settings.value('workspace/inspection_tab')
                tabs = self.window.inspection_tabs
                for index in range(tabs.count()):
                    if tabs.tabText(index) == tab:
                        tabs.setCurrentIndex(index)
                        break
            else:
                self.reset_layout()

    def save_workspace(self):
        self.settings.setValue('workspace/geometry', self.window.saveGeometry())
        # Focus hides docks temporarily. Persist the normal arrangement.
        state = self._focus_state if self.focus_active else self.window.saveState(_STATE_VERSION)
        self.settings.setValue('workspace/state', state)
        tabs = self.window.inspection_tabs
        index = self._focus_inspection_tab if self.focus_active else tabs.currentIndex()
        tab = tabs.tabText(index)
        self.settings.setValue('workspace/inspection_tab', tab)
        self.settings.sync()

    def reset_layout(self):
        if self.focus_active:
            self.exit_focus()
        areas = (Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea,
                 Qt.DockWidgetArea.BottomDockWidgetArea)
        for dock, area in zip(self.docks, areas):
            dock.setFloating(False)
            self.window.removeDockWidget(dock)
            self.window.addDockWidget(area, dock)
            dock.show()
        _set_bottom_corners(self.window)
        explorer, inspection, diagnostics = self.docks
        self.window.inspection_tabs.setCurrentWidget(self.window.inspector_panel)
        self.window.removeToolBar(self.toolbar)
        self.window.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar)
        self.toolbar.show()
        _set_default_dock_sizes(self.window, explorer, inspection, diagnostics)

    def toggle_focus(self, checked):
        if checked:
            self._focus_state = self.window.saveState(_STATE_VERSION)
            self._focus_inspection_tab = self.window.inspection_tabs.currentIndex()
            self.toolbar.show()
            self._focus_dock_actions_enabled = tuple(dock.toggleViewAction().isEnabled() for dock in self.docks)
            for dock in self.docks:
                dock.hide()
                dock.toggleViewAction().setEnabled(False)
            self.update_action_states()
        else:
            self.exit_focus()

    def exit_focus(self):
        if not self.focus_active:
            return
        state, self._focus_state = self._focus_state, None
        restored = self.window.restoreState(state, _STATE_VERSION)
        for dock, enabled in zip(self.docks, self._focus_dock_actions_enabled):
            dock.toggleViewAction().setEnabled(enabled)
        self._focus_dock_actions_enabled = ()
        if restored:
            self.window.inspection_tabs.setCurrentIndex(self._focus_inspection_tab)
            _set_bottom_corners(self.window)
        else:
            self.reset_layout()
        self._focus_inspection_tab = None
        self.focus_action.setChecked(False)
        self.update_action_states()
