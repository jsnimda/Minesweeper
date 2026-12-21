from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QComboBox

from .zoom_text import format_percent, parse_percent


class ZoomSelector(QComboBox):
    """Editable percentage which leaves the user's active edit untouched."""
    def __init__(self, viewer, actual_size_action=None):
        super().__init__()
        self.viewer = viewer
        self.dirty = False
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.addItems([f'{n}%' for n in (10, 25, 50, 75, 100, 200, 400, 800, 1600, 3200, 6400)])
        self.actual_size_action = actual_size_action
        if actual_size_action is not None:
            self.addItem(actual_size_action.text())
            self.actual_size_index = self.count() - 1
            actual_size_action.changed.connect(self._sync_actual_size)
            self._sync_actual_size()
        self.setMinimumWidth(90); self.setMaximumWidth(120)
        self.setToolTip('Physical magnification; enter a percentage')
        self.lineEdit().textEdited.connect(self._edited)
        self.lineEdit().editingFinished.connect(self.commit)
        self.activated.connect(self._selected)
        viewer.magnification_changed.connect(self.refresh)
        self.refresh(viewer.magnification())

    def _edited(self, text):
        self.dirty = True

    def _sync_actual_size(self):
        action = self.actual_size_action
        item = self.model().item(self.actual_size_index)
        item.setText(action.text())
        item.setIcon(action.icon())
        item.setEnabled(action.isEnabled())

    def _selected(self, index):
        if self.actual_size_action is not None and index == self.actual_size_index:
            self.dirty = False
            self.setCurrentIndex(-1)
            self.actual_size_action.trigger()
            self.refresh(self.viewer.magnification())
            return
        self.dirty = True
        self.commit()

    def refresh(self, value):
        if not self.dirty:
            self.setEditText(format_percent(value))

    def commit(self):
        if not self.dirty:
            return
        self.dirty = False
        try:
            self.viewer.set_magnification(parse_percent(self.currentText()))
        except ValueError:
            pass
        self.refresh(self.viewer.magnification())

    def event(self, event):
        if (event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Escape
                and not self.view().isVisible()):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and not self.view().isVisible():
            # Focus-out may emit editingFinished; clear the pending edit first.
            self.dirty = False
            self.refresh(self.viewer.magnification())
            self.viewer.setFocus(Qt.FocusReason.OtherFocusReason)
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        event.ignore()
