"""Adapt one existing recognition span without importing it as lifecycle work."""
from ..execution import OccurrenceTiming


def occurrence_from_trace_span(trace, span, *, category=None):
    """Copy a member span; retain its trace-local parent and host clock domain.

    TraceRecorder uses perf_counter_ns in the current process. Source timestamps
    are process-local host clock readings; they have no wall-clock epoch.
    """
    if not any(candidate is span for candidate in trace.spans):
        raise ValueError('Span does not belong to trace')
    return OccurrenceTiming(clock_domain='python.perf_counter_ns', start_ns=span.start_ns,
                            end_ns=span.end_ns, trace_id=trace.id, span_id=span.id,
                            parent_span_id=span.parent_id, category=category,
                            thread_id=span.thread_id, thread_name=span.thread_name)
