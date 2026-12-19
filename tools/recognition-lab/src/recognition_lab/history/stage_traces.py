"""Map measured trace evidence and explicit Run All outcomes to stages."""
from ..execution import Lifecycle, Outcome


_STANDALONE = {
    'yolo': ('Detection API', 'detection'),
    'geometry': ('Geometry API', 'geometry'),
    'cell': ('Cell recognition API', 'cell'),
    'numeric': ('Numeric recognition API', 'numeric'),
    'dense': ('Dense diagnostic re-inference', 'dense_inspection'),
}
_STAGES = {'Detection stage': 'detection', 'Geometry stage': 'geometry',
           'Cell recognition stage': 'cell'}


def _status(value):
    if value == 'completed':
        return Lifecycle.COMPLETED
    if value == 'failed':
        return Lifecycle.FAILED
    if isinstance(value, str) and value.startswith('skipped'):
        return Lifecycle.SKIPPED
    return None


def stage_evidence(kind, value, trace):
    """Yield stage evidence; explicit stage outcomes take precedence over spans.

    Numeric attempt spans represent separate work; their statuses are independent
    of the overall numeric wrapper, whose exceptions can be handled internally.
    """
    if kind != 'all':
        expected, category = _STANDALONE[kind]
        if trace is not None and trace.root.name == expected and _status(trace.root.status):
            root = trace.root
            yield root.name, category, root, _status(root.status), None
        return
    performance = getattr(value.result, 'run_performance', None)
    metadata = {}
    for category in ('detection', 'geometry', 'numeric', 'cell'):
        status = getattr(getattr(performance, category, None), 'status', None)
        metadata[category] = (status, _status(status))
    seen = set()
    if trace is not None and trace.root.name == 'Run All':
        root_id = trace.root.id
        for stage in trace.spans:
            if stage.parent_id != root_id:
                continue
            category = _STAGES.get(stage.name)
            if category == 'cell':
                attempts = [s for s in trace.spans if s.parent_id == stage.id and s.name.startswith('Grid (detection ')]
                if attempts:
                    seen.add('cell')
                    for attempt in attempts:
                        terminal = _status(attempt.status)
                        if terminal:
                            yield attempt.name, 'cell', attempt, terminal, None
                    continue
            if category:
                raw, terminal = metadata[category]
                terminal = terminal or _status(stage.status)
                if terminal:
                    seen.add(category)
                    yield stage.name, category, stage, terminal, Outcome('skipped', raw) if terminal == Lifecycle.SKIPPED else None
            elif stage.name == 'Numeric recognition stage':
                raw, overall = metadata['numeric']
                attempts = [s for s in trace.spans if s.parent_id == stage.id and '(detection ' in s.name]
                if overall == Lifecycle.SKIPPED:
                    seen.add('numeric')
                    yield stage.name, 'numeric', stage, overall, Outcome('skipped', raw)
                elif attempts:
                    seen.add('numeric')
                    for attempt in attempts:
                        terminal = _status(attempt.status)
                        if terminal:
                            yield attempt.name, 'numeric', attempt, terminal, None
                else:
                    terminal = overall or _status(stage.status)
                    if terminal:
                        seen.add('numeric')
                        yield stage.name, 'numeric', stage, terminal, None
    for category in ('detection', 'geometry', 'numeric', 'cell'):
        raw, terminal = metadata[category]
        if category not in seen and terminal in (Lifecycle.SKIPPED, Lifecycle.FAILED):
            yield category.capitalize() + ' stage', category, None, terminal, Outcome('skipped', raw) if terminal == Lifecycle.SKIPPED else None
