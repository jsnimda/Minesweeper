"""Dock layout, temporary focus mode and application-local workspace persistence."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMainWindow, QTabWidget


_STATE_VERSION = 2


def _set_bottom_corners(window):
    # Let Diagnostics (including the timeline) span beneath both side docks.
    window.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.BottomDockWidgetArea)
    window.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.BottomDockWidgetArea)


def _set_default_dock_sizes(window, explorer, inspector, diagnostics):
    window.resizeDocks([explorer, inspector], [250, 320], Qt.Orientation.Horizontal)
    window.resizeDocks([diagnostics], [125], Qt.Orientation.Vertical)


class WorkspaceController:
    @staticmethod
    def initialize_docks(window: QMainWindow, explorer, inspector, layers, solver, diagnostics):
        """Apply the initial sizing before the menus and main toolbar are built."""
        _set_bottom_corners(window)
        window.setTabPosition(Qt.DockWidgetArea.RightDockWidgetArea, QTabWidget.TabPosition.North)
        window.tabifyDockWidget(inspector, layers)
        window.tabifyDockWidget(inspector, solver)
        inspector.raise_()
        _set_default_dock_sizes(window, explorer, inspector, diagnostics)

    def __init__(self, window: QMainWindow, explorer, inspector, layers, solver, diagnostics, toolbar,
                 focus_action, settings, restore_enabled, update_action_states):
        self.window = window
        self.docks = (explorer, inspector, layers, solver, diagnostics)
        self.toolbar = toolbar
        self.focus_action = focus_action
        self.settings = settings
        self.restore_enabled = restore_enabled
        self.update_action_states = update_action_states
        self._focus_state = None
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
                # Older saved states contain the previous side-owned corners.
                _set_bottom_corners(self.window)
            else:
                self.reset_layout()

    def save_workspace(self):
        self.settings.setValue('workspace/geometry', self.window.saveGeometry())
        # Focus hides docks temporarily. Persist the normal arrangement.
        state = self._focus_state if self.focus_active else self.window.saveState(_STATE_VERSION)
        self.settings.setValue('workspace/state', state)
        self.settings.sync()

    def reset_layout(self):
        if self.focus_active:
            self.exit_focus()
        areas = (Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea,
                 Qt.DockWidgetArea.RightDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea,
                 Qt.DockWidgetArea.BottomDockWidgetArea)
        for dock, area in zip(self.docks, areas):
            dock.setFloating(False)
            self.window.removeDockWidget(dock)
            self.window.addDockWidget(area, dock)
            dock.show()
        _set_bottom_corners(self.window)
        explorer, inspector, layers, solver, diagnostics = self.docks
        self.window.tabifyDockWidget(inspector, layers)
        self.window.tabifyDockWidget(inspector, solver)
        inspector.raise_()
        self.window.removeToolBar(self.toolbar)
        self.window.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar)
        self.toolbar.show()
        _set_default_dock_sizes(self.window, explorer, inspector, diagnostics)

    def toggle_focus(self, checked):
        if checked:
            self._focus_state = self.window.saveState(_STATE_VERSION)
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
            _set_bottom_corners(self.window)
        else:
            self.reset_layout()
        self.focus_action.setChecked(False)
        self.update_action_states()
