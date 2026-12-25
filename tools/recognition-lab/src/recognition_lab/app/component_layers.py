"""Contextual visibility for component inspection and its independent Solver toggle."""
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QWidget

from ..viewer.component_visualization import prepare_components
from ..wheel_safe import WheelSafeSpinBox


class ComponentLayers:
    def __init__(self, group, solver, settings, redraw):
        self.group = group
        self.solver = solver
        self.settings = settings
        self.context = None
        self.has_overrides = any(key.startswith('layers/components/') for key in settings.allKeys())
        self.identity = self.overlay = None
        self.normal_solver = solver.isChecked()
        group.setCheckable(True)
        group.setChecked(False)
        group.setToolTip('Colors identify constraint groups. Amber outlines mark contributing clues.')
        form = group.layout()
        self.variables = QCheckBox('Variables')
        self.clues = QCheckBox('Contributing clues')
        self.names = QCheckBox('Variable names')
        self.names.setToolTip('Shown for individual components at readable zoom levels.')
        self.opacity = WheelSafeSpinBox()
        self.opacity.setRange(0, 100)
        self.opacity.setSuffix('%')
        try:
            self.opacity.setValue(settings.value('layers/component_opacity', 35, type=int))
        except (TypeError, ValueError):
            self.opacity.setValue(35)
        form.addRow(self.variables)
        form.addRow(self.clues)
        form.addRow(self.names)
        form.addRow('Opacity', self.opacity)
        self.opacity.valueChanged.connect(self._save_opacity)
        self.opacity.valueChanged.connect(redraw)
        group.toggled.connect(self._enable_children)
        self.controls = {
            'visible': group, 'variables': self.variables, 'clues': self.clues,
            'names': self.names, 'solver': solver,
        }
        for key, control in self.controls.items():
            control.toggled.connect(lambda checked, key=key: self._changed(key, checked))
            if control is not solver:
                control.toggled.connect(redraw)
        self._load(False)

    def _enable_children(self):
        # QGroupBox automatically disables its children before emitting toggled.
        if self.context and not self.group.isChecked():
            for child in self.group.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly):
                child.setEnabled(True)

    def _save_opacity(self, value):
        if value == 35:
            self.settings.remove('layers/component_opacity')
        else:
            self.settings.setValue('layers/component_opacity', value)

    def defaults(self):
        return dict(visible=self.context, variables=True, clues=True, names=True, solver=not self.context)

    def _load(self, context):
        if context and not self.context:
            self.normal_solver = self.solver.isChecked()
        self.context = context
        self.group.setEnabled(context)
        for key, default in self.defaults().items():
            if key == 'solver' and not context:
                value = self.normal_solver
            else:
                value = self.settings.value('layers/components/' + key, default, type=bool) if context else default
            control = self.controls[key]
            with QSignalBlocker(control):
                control.setChecked(value)
        self._enable_children()

    def _changed(self, key, checked):
        if not self.context:
            return
        path = 'layers/components/' + key
        if checked == self.defaults()[key]:
            self.settings.remove(path)
        else:
            self.settings.setValue(path, checked)
        self.has_overrides = any(key.startswith('layers/components/') for key in self.settings.allKeys())

    def restore(self):
        self.settings.remove('layers/components')
        self.has_overrides = False
        self.normal_solver = True
        self._load(self.context)

    def sync(self, snapshot, identity, source):
        context = identity is not None and identity.kind in ('components', 'component')
        evidence = snapshot.resolve(identity) if context and snapshot is not None else None
        context = evidence is not None
        if context != self.context:
            self._load(context)
        if not context or not source or not evidence.analysis.partition:
            self.identity = self.overlay = None
            return None
        if self.identity != identity:
            self.identity, self.overlay = identity, None
        if not self.group.isChecked():
            return None
        if self.overlay is None:
            self.overlay = prepare_components(evidence, identity.subindex)
        return self.overlay.draw, dict(variables=self.variables.isChecked(), clues=self.clues.isChecked(),
                                       names=self.names.isChecked(), opacity=self.opacity.value() / 100)
