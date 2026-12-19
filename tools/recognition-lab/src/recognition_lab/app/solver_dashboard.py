"""Solver and gameplay readiness presentation for the selected grid."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QFormLayout, QLabel, QSizePolicy,
                               QToolButton, QVBoxLayout, QWidget)

from ..wheel_safe import WheelSafeComboBox, WheelSafeSpinBox
from ..gameplay import select_guess


class SolverDashboard(QWidget):
    def __init__(self, actions, solver):
        super().__init__()
        layout = QVBoxLayout(self)
        summary = QFormLayout()
        summary.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        summary.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        summary.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.fields = {}
        for key, label in (
            ('grid', 'Selected grid'), ('counts', 'Cells'), ('risk', 'Lowest known risk'),
            ('method', 'Analysis method'), ('completion', 'Completion'), ('consistency', 'Consistency'),
            ('next_step', 'Next step'), ('guess', 'Guess probability'), ('readiness', 'Gameplay readiness'),
            ('duration', 'Duration'), ('nodes', 'Nodes'), ('search_calls', 'Search calls'),
        ):
            value = QLabel('—')
            value.setWordWrap(True)
            value.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            value.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.fields[key] = value
            summary.addRow(label, value)
        self.status = QLabel('No current solver analysis for the selected grid.')
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.status)
        layout.addLayout(summary)
        for key in ('analyze_board', 'play_next_step', 'recapture_analyze'):
            button = QToolButton()
            button.setDefaultAction(actions[key])
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            layout.addWidget(button)
        self.settings_toggle = QToolButton()
        self.settings_toggle.setText('Solver settings')
        self.settings_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.settings_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.settings_toggle.setCheckable(True)
        layout.addWidget(self.settings_toggle)
        self.settings_panel = QWidget()
        form = QFormLayout(self.settings_panel)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.mode = WheelSafeComboBox()
        for label, value in [('Deduction', 'deduction'), ('Probability', 'probability'), ('Auto', 'auto')]:
            self.mode.addItem(label, value)
        self.mode.setCurrentIndex(self.mode.findData('auto'))
        form.addRow('Mode', self.mode)
        self.manual_mines = QCheckBox('Manual total mine count')
        self.mines = WheelSafeSpinBox(); self.mines.setRange(0, 1_000_000); self.mines.setEnabled(False)
        form.addRow(self.manual_mines); form.addRow('Total mines', self.mines)
        self.budget = WheelSafeSpinBox(); self.budget.setRange(0, 1_000_000_000); self.budget.setValue(10_000)
        self.budget.setToolTip('Maximum search nodes for each component and solver stage.')
        form.addRow('Nodes per component', self.budget)
        self.auto_flag = QCheckBox('Auto flag mines'); self.auto_flag.setChecked(True)
        form.addRow(self.auto_flag)
        self.initial_delay = WheelSafeSpinBox(); self.initial_delay.setRange(0, 10_000)
        self.initial_delay.setValue(250); self.initial_delay.setSuffix(' ms')
        form.addRow('Initial delay', self.initial_delay)
        self.capture_delay = WheelSafeSpinBox(); self.capture_delay.setRange(0, 10_000)
        self.capture_delay.setValue(100); self.capture_delay.setSuffix(' ms')
        form.addRow('Capture delay', self.capture_delay)
        self.mouse_hold = WheelSafeSpinBox(); self.mouse_hold.setRange(0, 1_000)
        self.mouse_hold.setValue(20); self.mouse_hold.setSuffix(' ms')
        form.addRow('Mouse hold duration', self.mouse_hold)
        self.pre_click_delay = WheelSafeSpinBox(); self.pre_click_delay.setRange(0, 1_000)
        self.pre_click_delay.setValue(0); self.pre_click_delay.setSuffix(' ms')
        form.addRow('Pre-click delay', self.pre_click_delay)
        self.manual_mines.toggled.connect(self.mines.setEnabled)
        self.manual_mines.toggled.connect(solver.settings_changed)
        self.mines.valueChanged.connect(solver.settings_changed)
        self.mode.currentIndexChanged.connect(solver.settings_changed)
        self.budget.valueChanged.connect(solver.settings_changed)
        self.settings_panel.hide()
        self.settings_toggle.toggled.connect(self.settings_panel.setVisible)
        self.settings_toggle.toggled.connect(lambda expanded: self.settings_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow))
        layout.addWidget(self.settings_panel)
        layout.addStretch()

    def update_summary(self, grid, result, status, errors, plan):
        values = {key: '—' for key in self.fields}
        if grid is not None and grid.accepted_geometry is not None:
            x_edges, y_edges = grid.accepted_geometry
            values['grid'] = f'{len(y_edges) - 1} × {len(x_edges) - 1}'
        if result is not None:
            analysis = result.analysis
            values['counts'] = f'{len(analysis.safe)} safe · {len(analysis.mines)} mines · {len(analysis.unresolved)} unresolved'
            guess = None if analysis.safe else select_guess(analysis, result.request.recognition.board)
            risk = 0 if analysis.safe else (guess[0] if guess is not None else None)
            values['risk'] = f'{float(risk) * 100:.2f}%' if risk is not None else 'Unavailable'
            values['method'] = analysis.method.value.replace('_', ' ')
            values['completion'] = analysis.status.value.replace('_', ' ')
            values['consistency'] = analysis.consistency.value.replace('_', ' ')
            values['duration'] = f'{result.duration_ms:.1f} ms'
            values['nodes'] = f'{analysis.nodes:,}'
            values['search_calls'] = f'{analysis.search_calls:,}'
        if plan is not None:
            values['next_step'] = f'{len(plan.unflag)} unflag · {len(plan.flag)} flag · {len(plan.reveal)} reveal'
            if plan.guess_probability is not None:
                values['guess'] = f'{float(plan.guess_probability) * 100:.2f}%'
        values['readiness'] = 'Ready' if not errors else 'Requires: ' + ', '.join(errors)
        self.status.setText(status if result is None else 'Current solver analysis')
        for key, value in values.items():
            self.fields[key].setText(value)
