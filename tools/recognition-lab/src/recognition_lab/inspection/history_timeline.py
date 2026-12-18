"""Recorded lifecycle and measured occurrence timing in separate clock domains."""
from collections import defaultdict
from PySide6.QtWidgets import QLabel
from ..execution import Execution, Iteration, Operation
from ..recognition.trace import ExecutionTrace, TraceSpan
from ..diagnostics.timeline_panel import TimelinePanel


class HistoryTimeline:
    def __init__(self, history, diagnostics, explorer_tabs):
        self.history, self.diagnostics = history, diagnostics
        self.panel = TimelinePanel()
        self.panel.note.setText('Recorded timing')
        self.summary = QLabel('Timing unavailable')
        self.summary.setWordWrap(True)
        self.panel.layout().insertWidget(1, self.summary)
        self.index = diagnostics.addTab(self.panel, 'History timeline')
        diagnostics.setTabEnabled(self.index, False)
        self.saved_tab = None
        self.span_records = {}
        self.panel.span_selected.connect(self._span_selected)
        history.record_selected.connect(self.select_record)
        history.live_requested.connect(self.return_to_live)

    def select_record(self, identity):
        store = self.history.repository.store
        try: record = store.get(identity)
        except KeyError: return
        if self.saved_tab is None:
            self.saved_tab = self.diagnostics.currentWidget()
            self.diagnostics.setTabEnabled(self.index, True)
            self.diagnostics.setCurrentWidget(self.panel)
        execution = record if isinstance(record, Execution) else None
        if isinstance(record, (Operation, Iteration)):
            execution = store.get(record.execution_id)
        if execution is None:
            self.panel.set_traces(())
            self.summary.setText('Timing unavailable for input context')
            return
        traces = []
        self.span_records = {}
        if execution.started_ns is not None and execution.finished_ns is not None:
            root = TraceSpan(0, None, execution.name + ' · recording lifecycle', execution.started_ns,
                             execution.finished_ns, 0, 'Recording lifecycle', execution.status.value)
            traces.append(ExecutionTrace('lifecycle:' + execution.id, (root,)))
            self.span_records[('lifecycle:' + execution.id, 0)] = execution.id
        groups = defaultdict(list)
        def visit(parent):
            for child in store.children(parent.id):
                if isinstance(child, Operation) and child.occurrence is not None:
                    occ = child.occurrence.occurrence
                    groups[(occ.clock_domain, occ.trace_id)].append((child, occ))
                visit(child)
        visit(execution)
        for (domain, trace_id), entries in groups.items():
            start = min(occ.start_ns for _, occ in entries)
            end = max(occ.end_ns for _, occ in entries)
            spans = [TraceSpan(0, None, 'Measured interval bounds · ' + domain, start, end, 0, domain, 'completed')]
            for i, (op, occ) in enumerate(entries, 1):
                spans.append(TraceSpan(i, 0, op.name, occ.start_ns, occ.end_ns,
                                       occ.thread_id if isinstance(occ.thread_id, int) else 0,
                                       occ.thread_name or str(occ.thread_id or 'worker'), op.status.value))
            key = 'measured:' + trace_id + ':' + domain
            traces.append(ExecutionTrace(key, tuple(spans)))
            for i, (op, _) in enumerate(entries, 1):
                self.span_records[(key, i)] = op.id
        self.panel.set_traces(tuple(traces))
        duration = 'Unavailable' if execution.duration_ns is None else f'{execution.duration_ns / 1e6:.3f} ms'
        self.summary.setText(f'Execution recording lifecycle: {duration} · {execution.status.value}. '
                             'Measured operation intervals are shown separately by clock domain; bounds are not an operation.')

    def _span_selected(self, trace_id, span_id):
        identity = self.span_records.get((trace_id, span_id))
        if identity is not None:
            self.history.select_record(identity)

    def return_to_live(self):
        if self.saved_tab is not None:
            self.diagnostics.setCurrentWidget(self.saved_tab)
            self.diagnostics.setTabEnabled(self.index, False)
            self.saved_tab = None
            self.panel.set_traces(())
