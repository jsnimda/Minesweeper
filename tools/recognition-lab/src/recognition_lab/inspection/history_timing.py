"""Illustrative execution-relative timing records, independent of live traces."""
from dataclasses import dataclass

from ..recognition.trace import ExecutionTrace, TraceSpan
from .history_preview import PREVIEW


@dataclass(frozen=True)
class Timing:
    record_id: str
    execution_id: str
    iteration_id: str | None
    category: str
    start_ms: int
    end_ms: int
    outcome: str
    thread_id: int
    thread_name: str

    @property
    def duration_ms(self):
        return self.end_ms - self.start_ms


# Offsets are relative to each execution, never to another execution's clock.
_DATA = (
    ('E-001','E-001',None,'Execution',0,840,'completed'),
    ('O-001','E-001',None,'Recognition',0,800,'completed'),
    ('O-002','E-001',None,'Validation',800,840,'accepted'),
    ('E-002','E-002',None,'Execution',0,790,'completed'),
    ('O-003','E-002',None,'Recognition',0,750,'completed'),
    ('O-004','E-002',None,'Validation',750,790,'accepted'),
    ('E-003','E-003',None,'Execution',0,1200,'completed'),
    ('I-001','E-003','I-001','Iteration',0,1200,'completed'),
    ('O-005','E-003','I-001','Click',0,40,'completed'),
    ('O-006','E-003','I-001','Capture',25,245,'completed'),
    ('O-007','E-003','I-001','Recognition',230,480,'completed'),
    ('O-008','E-003','I-001','Validation',480,520,'rejected'),
    ('O-009','E-003','I-001','Capture',540,760,'completed'),
    ('O-010','E-003','I-001','Recognition',750,1010,'completed'),
    ('O-011','E-003','I-001','Validation',1020,1060,'accepted'),
    ('O-012','E-003','I-001','Solver',1070,1200,'completed'),
    ('E-004','E-004',None,'Execution',0,1100,'failed'),
    ('O-013','E-004',None,'Capture',0,250,'completed'),
    ('O-014','E-004',None,'Recognition',250,950,'completed'),
    ('O-015','E-004',None,'Validation',950,1100,'rejected'),
    ('E-005','E-005',None,'Execution',0,3000,'cancelled'),
    ('I-002','E-005','I-002','Iteration',0,1400,'completed'),
    ('O-016','E-005','I-002','Click',0,100,'completed'),
    ('O-017','E-005','I-002','Capture',90,390,'completed'),
    ('O-018','E-005','I-002','Recognition',360,1060,'completed'),
    ('O-019','E-005','I-002','Validation',1080,1180,'accepted'),
    ('O-020','E-005','I-002','Solver',1200,1400,'completed'),
    ('I-003','E-005','I-003','Iteration',1400,3000,'cancelled'),
    ('O-021','E-005','I-003','Click',1400,1500,'completed'),
    ('O-022','E-005','I-003','Capture',1500,1800,'completed'),
    ('O-023','E-005','I-003','Recognition',1800,2500,'completed'),
    ('O-024','E-005','I-003','Validation',2500,2600,'accepted'),
    ('O-025','E-005','I-003','Solver',2600,3000,'cancelled'),
)
# Explicit illustrative workers; overlapping sibling operations use distinct threads.
_WORKERS = {'O-006': (102, 'Capture worker'), 'O-007': (103, 'Recognition worker'),
            'O-009': (102, 'Capture worker'), 'O-010': (103, 'Recognition worker'),
            'O-017': (102, 'Capture worker'), 'O-018': (103, 'Recognition worker')}
TIMINGS = {row[0]: Timing(*row, *_WORKERS.get(row[0], (101, 'Coordinator'))) for row in _DATA}


@dataclass(frozen=True)
class PreviewSpan(TraceSpan):
    category: str = ''



def _records():
    def walk(record):
        yield record
        for child in record.children:
            yield from walk(child)
    return {record.id: record for root in PREVIEW for record in walk(root)}


RECORDS = _records()


def make_trace(scope_id):
    """Adapt preview timings to the existing trace layout; IDs remain explicitly mapped."""
    root = TIMINGS[scope_id]
    if root.category == 'Iteration':
        values = [root] + [value for value in TIMINGS.values()
                           if value.iteration_id == scope_id and value.record_id != scope_id]
    else:
        values = [root] + [value for value in TIMINGS.values()
                           if value.execution_id == scope_id and value.record_id != scope_id]
    ids = {value.record_id: index for index, value in enumerate(values)}
    spans = []
    for value in values:
        if value is root:
            parent = None
        elif root.category == 'Execution' and value.iteration_id and value.category != 'Iteration':
            parent = ids[value.iteration_id]
        else:
            parent = 0
        label = f'{RECORDS[value.record_id].name} · {value.record_id}'
        spans.append(PreviewSpan(ids[value.record_id], parent, label,
                               value.start_ms * 1_000_000, value.end_ms * 1_000_000,
                               value.thread_id, value.thread_name, value.outcome, category=value.category))
    return ExecutionTrace('preview:' + scope_id, tuple(spans)), ids
