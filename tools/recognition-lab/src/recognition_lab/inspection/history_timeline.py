"""Adapter between illustrative history records and the existing timeline panel."""
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox, QLabel

from ..diagnostics.timeline_panel import TimelinePanel
from .history_timing import TIMINGS, make_trace


class HistoryTimeline:
    def __init__(self, history, diagnostics, explorer_tabs):
        self.history = history
        self.diagnostics = diagnostics
        self.explorer_tabs = explorer_tabs
        self.panel = TimelinePanel()
        self.panel.canvas.preview = True
        self.panel.note.setText('PREVIEW')
        self.panel.note.setToolTip('Illustrative offsets; no real activity or concurrency is recorded.')
        self.panel.canvas.setToolTip('Illustrative history preview. Hover over an interval for details.')
        self.panel.jobs.setToolTip('Illustrative execution or iteration scope.')
        self.panel.levels.setToolTip('Show hierarchy levels of preview operations.')
        self.panel.fit_button.setToolTip('Fit the selected preview scope')
        self.scope = QComboBox()
        self.scope.addItems(['Execution', 'Iteration'])
        self.scope.model().item(1).setEnabled(False)
        self.scope.setToolTip('Choose the timeline scope')
        self.panel.layout().itemAt(0).layout().insertWidget(1, self.scope)
        self.summary = QLabel('PREVIEW · Timing unavailable for this record')
        self.summary.setWordWrap(True)
        self.panel.layout().insertWidget(1, self.summary)
        self.index = diagnostics.addTab(self.panel, 'History timeline · Preview')
        diagnostics.setTabEnabled(self.index, False)
        self.identity = None
        self.ids = {}
        self.scope_id = None
        self.saved_tab = None
        self.saved_tab_enabled = None
        history.record_selected.connect(self.select_record)
        history.live_requested.connect(self.return_to_live)
        self.panel.span_selected.connect(self._selected_span)
        self.scope.currentTextChanged.connect(self._scope_changed)

    def select_record(self, identity):
        if self.saved_tab is None:
            self.saved_tab = self.diagnostics.currentWidget()
            self.saved_tab_enabled = tuple(self.diagnostics.isTabEnabled(i) for i in range(self.diagnostics.count()))
            self.diagnostics.setTabEnabled(self.index, True)
            self.diagnostics.setCurrentWidget(self.panel)
            for i in range(self.diagnostics.count()):
                if i != self.index:
                    self.diagnostics.setTabEnabled(i, False)
        old = TIMINGS.get(self.identity)
        self.identity = identity
        timing = TIMINGS.get(identity)
        iteration_available = timing is not None and timing.iteration_id is not None
        self.scope.model().item(1).setEnabled(iteration_available)
        if timing is None or not iteration_available:
            scope = 'Execution'
        elif timing.category == 'Iteration':
            scope = 'Iteration'
        elif timing.category == 'Execution' or old is None or old.execution_id != timing.execution_id:
            scope = 'Execution'
        elif self.scope.currentText() == 'Iteration' and old.iteration_id != timing.iteration_id:
            scope = 'Execution'
        else:
            scope = self.scope.currentText()
        with QSignalBlocker(self.scope):
            self.scope.setCurrentText(scope)
        self._update()

    def _scope_changed(self, *args):
        if self.scope.currentText() == 'Iteration' and not self.scope.model().item(1).isEnabled():
            with QSignalBlocker(self.scope):
                self.scope.setCurrentText('Execution')
        self._update()

    def _update(self):
        timing = TIMINGS.get(self.identity)
        scope_id = None if timing is None else (timing.execution_id if self.scope.currentText() == 'Execution'
                                                else timing.iteration_id)
        if scope_id is None:
            self.scope_id = None
            self.ids = {}
            self.panel.set_traces(())
            self.summary.setText('PREVIEW · Timing unavailable for this record or scope')
            return
        if scope_id != self.scope_id:
            trace, self.ids = make_trace(scope_id)
            self.scope_id = scope_id
            self.panel.set_traces((trace,))
        self.panel.select_span('preview:' + scope_id, self.ids.get(self.identity), reveal=True)
        scope = TIMINGS[scope_id]
        elapsed_start = timing.start_ms - scope.start_ms
        elapsed_end = timing.end_ms - scope.start_ms
        self.summary.setText(f'PREVIEW · Elapsed {elapsed_start}–{elapsed_end} ms · '
                             f'{self.scope.currentText()} wall time {scope.duration_ms} ms · '
                             f'Selected duration {timing.duration_ms} ms · {timing.outcome}\n'
                             'Intervals may overlap; operation durations are not additive.')

    def _selected_span(self, trace_id, span_id):
        if trace_id != 'preview:' + str(self.scope_id):
            return
        identity = next((key for key, value in self.ids.items() if value == span_id), None)
        if identity is not None and identity != self.identity:
            self.history.select_record(identity)
            self.explorer_tabs.setCurrentWidget(self.history)

    def return_to_live(self):
        if self.saved_tab is None:
            return
        for i, enabled in enumerate(self.saved_tab_enabled):
            self.diagnostics.setTabEnabled(i, enabled)
        self.diagnostics.setCurrentWidget(self.saved_tab)
        self.saved_tab = self.saved_tab_enabled = None
        self.identity = self.scope_id = None
        self.ids = {}
        self.panel.set_traces(())
