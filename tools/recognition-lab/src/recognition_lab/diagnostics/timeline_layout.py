"""Layout and navigation of measured host spans, with no GUI dependencies.

Only spans in a single ExecutionTrace share an axis. Nested intervals may
contain or overlap other intervals; lane allocation never serializes them.
"""
from dataclasses import dataclass
from math import ceil, floor, log10

from ..recognition.trace import ExecutionTrace, TraceSpan


@dataclass(frozen=True)
class TimelineEvent:
    span: TraceSpan
    start_ms: float
    end_ms: float
    depth: int
    group_id: int


@dataclass(frozen=True)
class TimelineLane:
    thread_id: int | None
    thread_name: str
    thread_index: int
    depth: int
    track: int
    events: tuple[TimelineEvent, ...]
    category: str | None = None

    @property
    def label(self):
        track = f' / {self.track + 1}' if self.track else ''
        return f'T{self.thread_index} L{self.depth}{track} · {self.thread_name}'


def layout_trace(trace: ExecutionTrace, *, group_by_category=False) -> tuple[TimelineLane, ...]:
    """Preserve measured offsets; group by thread, hierarchy level and overlap.

    The recorder assigns parents before children. Multiple overlapping spans
    at the same depth on a thread get distinct tracks rather than hidden bars.
    """
    root = trace.root
    origin = root.start_ns
    depths, groups = {}, {}
    threads = {}
    buckets = {}
    for span in trace.spans:
        parent = span.parent_id
        depth = 0 if parent is None else depths[parent] + 1
        group = span.id if depth <= 1 else groups[parent]
        depths[span.id], groups[span.id] = depth, group
        if span.status == 'bounds':
            continue
        key = span.category if group_by_category else span.thread_id
        threads.setdefault(key, key if group_by_category else span.thread_name)
        event = TimelineEvent(span, (span.start_ns - origin) / 1e6,
                              (span.end_ns - origin) / 1e6, depth, group)
        buckets.setdefault((key, depth), []).append(event)

    lanes = []
    for index, (key_value, name) in enumerate(threads.items(), 1):
        for (_, depth), events in sorted((key, values) for key, values in buckets.items()
                                          if key[0] == key_value):
            tracks = []
            for event in sorted(events, key=lambda e: (e.start_ms, e.end_ms, e.span.id)):
                for track in tracks:
                    last = track[-1]
                    # Two instantaneous events at the same instant need separate tracks.
                    if last.end_ms <= event.start_ms and last.start_ms != event.start_ms:
                        track.append(event)
                        break
                else:
                    tracks.append([event])
            lanes.extend(TimelineLane(None if group_by_category else key_value, '' if group_by_category else name,
                                      index, depth, i, tuple(track), name if group_by_category else None)
                         for i, track in enumerate(tracks))
    return tuple(lanes)


def event_at(lane: TimelineLane, time_ms: float, tolerance_ms: float = 0.) -> TimelineEvent | None:
    """Prefer a containing interval; otherwise allow a small marker hit radius."""
    def distance(event):
        return max(event.start_ms - time_ms, time_ms - event.end_ms, 0.)

    candidates = (event for event in lane.events if distance(event) <= tolerance_ms)
    return min(candidates, key=lambda event: (distance(event), event.end_ms - event.start_ms,
                                               event.span.id), default=None)


@dataclass(frozen=True)
class TimelineRange:
    """Visible time window in ms relative to one job's monotonic start."""
    extent_ms: float
    start_ms: float
    width_ms: float

    @classmethod
    def fit(cls, duration_ms):
        # A zero-duration measured span is drawn as an instant on a 1 ns axis.
        extent = max(float(duration_ms), 1e-6)
        return cls(extent, 0., extent)

    @property
    def end_ms(self):
        return self.start_ms + self.width_ms

    @property
    def zoom_factor(self):
        return self.extent_ms / self.width_ms

    def _with(self, start, width):
        return TimelineRange(self.extent_ms, min(max(0., start), self.extent_ms - width), width)

    def pan_to(self, start_ms):
        return self._with(start_ms, self.width_ms)

    def zoom(self, factor, anchor=0.5):
        if factor <= 0:
            raise ValueError('Zoom factor must be positive')
        anchor = min(max(0., anchor), 1.)
        minimum = max(1e-6, self.extent_ms / 100_000)
        width = min(max(minimum, self.width_ms / factor), self.extent_ms)
        return self._with(self.start_ms + (self.width_ms - width) * anchor, width)

    def reveal(self, start_ms, end_ms):
        """Pan to a selected event if it is outside the view; do not change zoom."""
        if end_ms < self.start_ms or start_ms > self.end_ms:
            return self.pan_to((start_ms + end_ms - self.width_ms) / 2)
        if end_ms - start_ms <= self.width_ms:
            if start_ms < self.start_ms:
                return self.pan_to(start_ms)
            if end_ms > self.end_ms:
                return self.pan_to(end_ms - self.width_ms)
        return self


def ruler_ticks(view: TimelineRange, count=6):
    """Nice 1/2/5 time ticks with stable positions during horizontal scrolling."""
    rough = max(1e-6, view.width_ms / max(1, count))
    power = 10. ** floor(log10(rough))
    step = next((factor * power for factor in (1, 2, 5, 10) if factor * power >= rough), 10 * power)
    digits = max(0, min(6, -floor(log10(step) + 1e-10)))
    first = ceil(view.start_ms / step - 1e-10)
    last = floor(view.end_ms / step + 1e-10)
    return tuple((index * step, f'{index * step:.{digits}f}') for index in range(first, last + 1))
