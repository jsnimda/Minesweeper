"""Read-only timing projection for the shared diagnostics widgets."""
from collections import defaultdict
from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from ..diagnostics.performance_tree import PerformanceNode, trace_node
from ..execution import Execution, Iteration, Operation
from ..recognition.trace import ExecutionTrace, TraceSpan


def _label(record):
    return f'{record.name} · {record.readable_id or record.id}'


def _presentation(records, events, raw_traces, solver_results=()):
    if not records:
        return (), (), {}, {}, {}
    execution = records[0]
    by_id = {record.id: record for record in records}
    children = defaultdict(list)
    lifecycle_ids = {}
    lifecycle = []
    lifecycle_key = 'lifecycle:' + execution.id
    occurrences = defaultdict(dict)
    associations = {}
    preferred = {}

    for record in records:
        if isinstance(record, Operation):
            parent = record.parent_operation_id or record.iteration_id or execution.id
            if record.occurrence:
                occurrence = record.occurrence.occurrence
                occurrences[occurrence.clock_domain, occurrence.trace_id].setdefault(
                    occurrence.span_id, (record, occurrence))
        else:
            parent = execution.id
        if record is not execution:
            children[parent].append(record)
        if record.duration_ns is not None:
            span_id = len(lifecycle)
            lifecycle_ids[record.id] = span_id
            lifecycle.append(TraceSpan(span_id, lifecycle_ids.get(parent) if record is not execution else None,
                                       f'{_label(record)} · {type(record).__name__.lower()} recording lifecycle',
                                       record.started_ns, record.finished_ns, 0, 'History recorder',
                                       record.status.value))
            associations[lifecycle_key, span_id] = record.id
            preferred[record.id] = lifecycle_key, span_id

    # An unfinished execution has no elapsed lifecycle extent. Individual
    # completed descendants can still be drawn using their recorded bounds.
    traces = []
    if lifecycle:
        if execution.id not in lifecycle_ids:
            bounds = TraceSpan(len(lifecycle), None, 'Recorded lifecycle bounds',
                               min(span.start_ns for span in lifecycle),
                               max(span.end_ns for span in lifecycle), 0, 'History recorder', 'bounds')
            lifecycle = [bounds, *(replace(span, parent_id=bounds.id) if span.parent_id is None else span
                                   for span in lifecycle)]
        traces.append(ExecutionTrace(lifecycle_key, tuple(lifecycle)))

    measured_by_scope = defaultdict(list)
    raw = {('python.perf_counter_ns', trace.id): (producer, trace) for producer, trace in raw_traces}
    for domain, identity in dict.fromkeys((*occurrences, *raw)):
        entries = occurrences[domain, identity]
        producer, trace = raw.get((domain, identity), (execution.id, None))
        # Length-prefix the trace identity so arbitrary domain and trace names
        # cannot collide in the shared Timeline's string keys.
        key = f'measured:{len(identity)}:{identity}:{domain}'
        if trace is None:
            parents = defaultdict(list)
            for span_id, (_, occurrence) in entries.items():
                parent = occurrence.parent_span_id
                parents[parent if parent in entries else None].append(span_id)
            root_id = max(entries) + 1
            bounds = TraceSpan(root_id, None, f'Measured interval bounds · {domain}',
                               min(occ.start_ns for _, occ in entries.values()),
                               max(occ.end_ns for _, occ in entries.values()), 0, domain, 'bounds')

            def spans(parent, parent_id):
                for span_id in parents[parent]:
                    record, occ = entries[span_id]
                    yield TraceSpan(span_id, parent_id, _label(record), occ.start_ns, occ.end_ns,
                                    occ.thread_id if occ.thread_id is not None else 0,
                                    occ.thread_name or str(occ.thread_id or 'Worker'), record.status.value)
                    yield from spans(span_id, span_id)

            trace = ExecutionTrace(key, (bounds, *spans(None, root_id)))
        else:
            trace = ExecutionTrace(key, tuple(
                replace(span, name=f'{span.name} · {entries[span.id][0].readable_id or entries[span.id][0].id}')
                if span.id in entries else span for span in trace.spans))
        traces.append(trace)
        if trace.root.status != 'bounds' and producer in by_id:
            # A retained trace artifact has an explicit producer. Internal
            # spans still require a recorded span-to-operation association.
            associations[key, trace.root.id] = producer
        for span in trace.spans:
            if span.id in entries:
                record, _ = entries[span.id]
                associations[key, span.id] = record.id
                preferred[record.id] = key, span.id

        def measured(node):
            scope = associations.get((key, node.span_id))
            record = by_id.get(scope)
            lifecycle_detail = ()
            if record is not None:
                elapsed = 'Unavailable' if record.duration_ns is None else f'{record.duration_ns / 1e6:.3f} ms'
                lifecycle_detail = (('History record', _label(record)),
                                    (f'{type(record).__name__} lifecycle', elapsed))
            return replace(node, key=f'{key}/{node.key}', share_enabled=False,
                           details=node.details + (('Clock domain', domain), ('Source trace', identity))
                           + lifecycle_detail,
                           children=tuple(measured(child) for child in node.children))

        branch = measured(trace_node(trace))
        if trace.root.status == 'bounds':
            branch = replace(branch, duration_ms=None, trace_id=None, span_id=None, status=None,
                             measurement='Grouping by source trace',
                             description='The Timeline uses the recorded interval bounds as its display extent.')
        measured_by_scope[producer if producer in by_id else execution.id].append(branch)

    workloads = defaultdict(list)
    solver_details = {}
    for producer, result, duration in solver_results:
        analysis = result.analysis
        solver_details[producer] = tuple(
            (f'Solver {field.replace("_", " ")}', str(getattr(analysis, field)))
            for field in ('method', 'status', 'nodes', 'search_calls') if hasattr(analysis, field))
        if duration is not None:
            solver_details[producer] += (('Reported solver computation (inclusive)',
                                          f'{duration:.3f} ms'),)
        for kind, label in (('components', 'CSP component'), ('counting', 'Model counting component')):
            for index, component in enumerate(getattr(analysis, kind), 1):
                details = tuple((field.replace('_', ' ').capitalize(), str(getattr(component, field)))
                                for field in ('status', 'nodes', 'search_calls') if hasattr(component, field))
                workloads[producer].append(PerformanceNode(
                    f'{kind}:{index}', f'{label} {index}', 'Workload recorded with the solver result.',
                    measurement='Workload only', details=details, share_enabled=False))

    record_keys = {}

    def node(record, prefix):
        key = f'{prefix}/{record.id}'
        record_keys[record.id] = key
        span_id = lifecycle_ids.get(record.id)
        kind = f'{type(record).__name__} lifecycle'
        details = [('Measured occurrence', (
            f'{record.occurrence.occurrence.duration_ns / 1e6:.3f} ms' if record.occurrence
            else 'Unavailable'))] if isinstance(record, Operation) else []
        details.extend(solver_details.get(record.id, ()))
        if record is execution:
            details += [('Gameplay timing summary (recorded aggregates and total elapsed)', event.detail)
                        for event in events if event.detail]
        return PerformanceNode(
            record.id, _label(record), f'{kind} on the History recording clock.',
            None if record.duration_ns is None else record.duration_ns / 1e6,
            status=record.status.value, measurement=kind, details=tuple(details),
            children=tuple(node(child, key) for child in children[record.id]) + tuple(measured_by_scope[record.id]),
            trace_id=lifecycle_key if span_id is not None else None, span_id=span_id,
            measurements=tuple(workloads[record.id]),
            execution_id=execution.id if record is execution else None,
            session_execution_id=execution.readable_id or execution.id, share_enabled=False)

    return (node(execution, ''),), tuple(traces), associations, preferred, record_keys


class HistoryTimeline:
    """Switch the shared widgets between live retention and recorded History."""
    def __init__(self, window):
        self.window = window
        self.history = window.history_panel
        self.diagnostics = window.diagnostics_panel
        self.panel = self.diagnostics.timeline
        self.performance = window.performance_panel
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        self.panel.layout().insertWidget(1, self.summary)
        self.summary.hide()
        self.saved_tab = None
        self.scope = None
        self.navigating = False
        self.span_records = {}
        self.span_parents = {}
        self.history.record_selected.connect(self.select_record)
        self.history.records_refreshed.connect(self.refresh)

    def refresh(self):
        if self.saved_tab is not None and self.window.history_viewer.active and not self.navigating:
            self.select_record(self.window.history_viewer.record.id, refresh=True)

    def select_record(self, identity, *, refresh=False):
        if not self.window.history_viewer.active:
            return
        repository = self.history.repository
        store = repository.store
        identity = identity[0] if isinstance(identity, tuple) else identity
        record = store.get(identity)
        if self.saved_tab is None:
            self.saved_tab = self.diagnostics.currentWidget()
            self.performance.enter_history(self.navigate)
            self.summary.show()
            self.panel.note.setText('History')
            self.panel.set_historical(True)
        execution = record if isinstance(record, Execution) else None
        if isinstance(record, (Operation, Iteration)):
            execution = store.get(record.execution_id)
        records = ()
        events = ()
        references = ()
        if execution is not None:
            def walk(parent):
                yield parent
                for child in store.children(parent.id):
                    yield from walk(child)

            records = tuple(walk(execution))
            events = tuple(event for event in store.events(execution.id) if event.event_type == 'gameplay_timing')
            references = tuple(ref for ref in store.execution_output_artifacts(execution.id)
                               if ref.artifact_type in ('recognition_trace', 'solver_trace', 'solver_result')
                               and repository.has_payload(ref.id))
        scope = (records, events, references)
        changed = scope != self.scope
        if changed:
            self.scope = scope
            raw, solver_results = [], []
            for ref in references:
                if ref.artifact_type == 'solver_result':
                    if repository.solver_sources(ref.id) is not None:
                        solver_results.append((ref.producer_id, repository.payload(ref.id),
                                               repository.solver_duration(ref.id)))
                else:
                    raw.append((ref.producer_id, repository.payload(ref.id)))
            roots, traces, self.span_records, self.preferred, self.record_keys = _presentation(
                records, events, raw, solver_results)
            self.span_parents = {(trace.id, span.id): (trace.id, span.parent_id)
                                 for trace in traces for span in trace.spans if span.parent_id is not None}
            self.performance.set_executions(
                roots, traces,
                trace_execution_ids={trace.id: execution.readable_id for trace in traces})
        if not self.navigating and (changed or not refresh):
            preferred = self.preferred.get(identity)
            key = self.performance.trace_key(preferred) if preferred else self.record_keys.get(identity)
            self.performance.select_key(key)
            if preferred is None:
                # Retain a useful axis for an untimed selection in this execution.
                if execution is not None and (fallback := self.preferred.get(execution.id)):
                    self.panel.select_span(*fallback)
                self.panel.select_span()
        duration = 'unavailable' if getattr(record, 'duration_ns', None) is None else (
            f'{record.duration_ns / 1e6:.3f} ms')
        if execution is None:
            self.summary.setText('History · Timing unavailable for input context')
        else:
            self.summary.setText(f'History · {_label(execution)}\n{_label(record)} · {record.status.value} · '
                                 f'recording lifecycle {duration}. Measured intervals are shown separately by clock domain and trace.')
        self.window.refresh_inspector_tabs()

    def navigate(self, node, *, reveal=False):
        if self.navigating:
            return
        self.navigating = True
        try:
            span = (node.trace_id, node.span_id)
            while span not in self.span_records and span in self.span_parents:
                span = self.span_parents[span]
            identity = self.span_records.get(span)
            if identity is None and node.key in self.record_keys:
                identity = node.key
            if identity is not None:
                self.history.select_record(identity, inspection_only=True)
            if reveal:
                self.window.select_inspector_page('performance')
        finally:
            self.navigating = False

    def return_to_live(self):
        if self.saved_tab is None:
            return
        self.panel.note.setText('Host, not GPU')
        self.panel.set_historical(False)
        self.summary.hide()
        self.performance.leave_history()
        self.diagnostics.setCurrentWidget(self.saved_tab)
        self.saved_tab = self.scope = None
        self.span_records = {}
        self.span_parents = {}
        self.window.refresh_inspector_tabs()
