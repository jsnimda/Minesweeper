"""Retrospective monotonic occurrence timing, separate from work lifecycle."""
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class OccurrenceTiming:
    """A measured interval in an explicitly named source clock domain.

    Trace IDs scope span IDs and parent IDs; a parent span need not itself be
    associated with a historical operation. There is no inferred wall time or
    cross-domain comparison. Category and thread are independent annotations.
    """
    clock_domain: str
    start_ns: int
    end_ns: int
    trace_id: str
    span_id: int
    parent_span_id: int | None
    category: str | None = None
    thread_id: int | str | None = None
    thread_name: str | None = None

    def __post_init__(self):
        if not isinstance(self.clock_domain, str) or not self.clock_domain:
            raise ValueError('Clock domain must be a nonempty string')
        if not isinstance(self.trace_id, str) or not self.trace_id:
            raise ValueError('Trace identity must be a nonempty string')
        if type(self.start_ns) is not int or type(self.end_ns) is not int or self.start_ns < 0 or self.end_ns < self.start_ns:
            raise ValueError('Occurrence timestamps must be nonnegative integer nanoseconds in order')
        if type(self.span_id) is not int or self.span_id < 0:
            raise ValueError('Span identity must be a nonnegative integer')
        if self.parent_span_id is not None and (type(self.parent_span_id) is not int or self.parent_span_id < 0 or self.parent_span_id == self.span_id):
            raise ValueError('Invalid parent span identity')
        if self.category is not None and not isinstance(self.category, str):
            raise ValueError('Category must be a string')
        if self.thread_id is not None and type(self.thread_id) not in (int, str):
            raise ValueError('Thread identity must be an integer or string')
        if self.thread_name is not None and not isinstance(self.thread_name, str):
            raise ValueError('Thread name must be a string')

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


@dataclass(frozen=True, slots=True)
class RecordedOccurrence:
    """Occurrence and independent wall/monotonic time at which it was recorded."""
    occurrence: OccurrenceTiming
    recorded_at: datetime
    recorded_ns: int
