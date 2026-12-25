"""Layout and navigation of measured host spans, with no GUI dependencies.

Only spans in a single ExecutionTrace share an axis. Nested intervals may
contain or overlap other intervals; lane allocation never serializes them.
"""
from dataclasses import dataclass
from math import ceil, floor, isfinite, log10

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
    thread_id: int
    thread_name: str
    thread_index: int
    depth: int
    track: int
    events: tuple[TimelineEvent, ...]

    @property
    def label(self):
        track = f' / {self.track + 1}' if self.track else ''
        return f'T{self.thread_index} L{self.depth}{track} · {self.thread_name}'


def layout_trace(trace: ExecutionTrace) -> tuple[TimelineLane, ...]:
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
        key = span.thread_id
        threads.setdefault(key, span.thread_name)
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
            lanes.extend(TimelineLane(key_value, name, index, depth, i, tuple(track))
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
        extent = max(float(duration_ms), 1e-6) if isfinite(duration_ms) else 1e-6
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

    @property
    def minimum_ms(self):
        return max(1e-6, self.extent_ms / 100_000)

    def fraction(self, time_ms):
        return (time_ms - self.start_ms) / self.width_ms

    def time_at(self, fraction):
        return self.start_ms + fraction * self.width_ms

    def pan_pixels(self, pixels, plot_width):
        return self.pan_to(self.time_at(pixels / plot_width)) if plot_width > 0 else self

    def fit_interval(self, start, end):
        width = min(self.extent_ms, max(self.minimum_ms, 1.2 * (end - start)))
        return self._with((start + end - width) / 2, width)

    def resize_left(self, start):
        end = self.end_ms
        start = max(0., min(start, end - self.minimum_ms))
        return TimelineRange(self.extent_ms, start, max(self.minimum_ms, end - start))

    def resize_right(self, end):
        width = max(self.minimum_ms, min(end, self.extent_ms) - self.start_ms)
        return TimelineRange(self.extent_ms, self.start_ms, width)

    def zoom(self, factor, anchor=0.5):
        if factor <= 0 or not isfinite(factor):
            raise ValueError('Zoom factor must be positive')
        anchor = min(max(0., anchor), 1.)
        minimum = self.minimum_ms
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
    step = _tick_step(view, count)
    digits = max(0, min(6, -floor(log10(step) + 1e-10)))
    first = ceil(view.start_ms / step - 1e-10)
    last = floor(view.end_ms / step + 1e-10)
    return tuple((index * step, f'{index * step:.{digits}f}') for index in range(first, last + 1))


def _tick_step(view, count):
    rough = max(1e-6, view.width_ms / max(1, count))
    power = 10. ** floor(log10(rough))
    return next(factor * power for factor in (1, 2, 5, 10) if factor * power >= rough)


def ruler_marks(view, width, font):
    """Return absolute offsets, with empty labels for minor ticks."""
    scale, unit = (1000, 'µs') if view.width_ms < 1 else (
        (.001, 's') if view.width_ms >= 1000 else (1, 'ms'))
    digits = min(6, max(0, -floor(log10(view.width_ms * scale / 6))))
    sample = f'{view.end_ms * scale:.{digits}f} {unit}'
    count = max(1, width // (font.horizontalAdvance(sample) + 12))
    step = _tick_step(view, count)
    decimals = max(0, -floor(log10(step * scale) + 1e-10))
    divisions = 5 if width * step / view.width_ms >= 30 else 1
    minor = step / divisions
    for i in range(ceil(view.start_ms / minor), floor(view.end_ms / minor) + 1):
        time = i * minor
        label = f'{time * scale:.{decimals}f} {unit}' if i % divisions == 0 else ''
        yield time, label


@dataclass(frozen=True)
class Measurement:
    start_ms: float
    end_ms: float

    @classmethod
    def between(cls, a, b, extent):
        return cls(max(0., min(a, b, extent)), min(extent, max(a, b, 0.)))

    @property
    def duration_ms(self):
        return self.end_ms - self.start_ms

    def translate(self, delta, extent):
        if delta <= -self.start_ms:
            return Measurement(0., self.duration_ms)
        if delta >= extent - self.end_ms:
            return Measurement(extent - self.duration_ms, extent)
        return Measurement(self.start_ms + delta, self.end_ms + delta)


def format_offset(ms):
    if 0 < ms < .001:
        return f'{ms * 1e6:.3g} ns'
    if 0 < ms < 1:
        return f'{ms * 1000:.5g} µs'
    if ms >= 1000:
        return f'{ms / 1000:.9f}'.rstrip('0').rstrip('.') + ' s'
    return f'{ms:.6f}'.rstrip('0').rstrip('.') + ' ms'
