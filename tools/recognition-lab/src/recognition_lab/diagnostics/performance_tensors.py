"""Pure tensor workload summaries and derived parent totals from performance nodes."""
from dataclasses import dataclass


_SUBSYSTEM_ORDER = ('detection', 'geometry', 'cell', 'numeric')
_SUBSYSTEM_LABELS = {
    'detection': 'Detection',
    'geometry': 'Geometry',
    'cell': 'Cell',
    'numeric': 'Numeric',
}


def subsystem_label(subsystem):
    if subsystem is None:
        return 'Unavailable'
    return _SUBSYSTEM_LABELS.get(subsystem, subsystem.replace('_', ' ').title())


def is_forward_node(node):
    return node.forward_subsystem is not None and node.forward_operation is not None


@dataclass(frozen=True)
class TensorGroup:
    metadata: object
    occurrences: int
    samples: int | None


@dataclass(frozen=True)
class TensorSummary:
    role: str
    subsystem: str
    operation: str
    operation_label: str
    groups: tuple[TensorGroup, ...]

    @property
    def category(self):
        return subsystem_label(self.subsystem)


@dataclass(frozen=True)
class TensorWorkloadSummary:
    forward_count: int
    input_metadata_count: int
    output_metadata_count: int
    summaries: tuple[TensorSummary, ...]

    @property
    def input_missing_count(self):
        return self.forward_count - self.input_metadata_count

    @property
    def output_missing_count(self):
        return self.forward_count - self.output_metadata_count


@dataclass(frozen=True)
class WorkloadTotals:
    inputs: int | None
    inputs_derived: bool
    passes: int | None
    passes_derived: bool
    forward_count: int
    subsystem_inputs: tuple[tuple[str, int | None], ...] = ()


def _forward_nodes(node, include_self=False):
    found = []
    if include_self and is_forward_node(node):
        found.append(node)
    for child in node.children:
        found.extend(_forward_nodes(child, include_self=True))
    return found


def summarize_tensor_workload(node, *, include_self=False):
    forwards = _forward_nodes(node, include_self=include_self)
    if not forwards:
        return TensorWorkloadSummary(0, 0, 0, ())
    input_metadata_count = sum(forward.input_tensors is not None for forward in forwards)
    output_metadata_count = sum(forward.output_tensors is not None for forward in forwards)
    groups = {}
    order = []
    for forward in forwards:
        inputs = forward.input_tensors or ()
        outputs = forward.output_tensors or ()
        if not inputs and not outputs:
            continue
        subsystem = forward.forward_subsystem
        operation = forward.forward_operation
        operation_label = forward.label
        for role, tensors in (('Input', inputs), ('Output', outputs)):
            for index, metadata in enumerate(tensors):
                key = (role, subsystem, operation, operation_label, metadata)
                if key not in groups:
                    groups[key] = [0, 0, True]
                    order.append(key)
                entry = groups[key]
                entry[0] += 1
                primary = (role == 'Input' and index == 0 and metadata.batch_size is not None
                           and forward.inputs is not None and forward.inputs == metadata.batch_size)
                if primary:
                    entry[1] += forward.inputs
                else:
                    entry[2] = False
    summaries = []
    for key in order:
        role, subsystem, operation, operation_label, metadata = key
        occurrences, samples, sample_supported = groups[key]
        summaries.append((role, subsystem, operation, operation_label,
                          TensorGroup(metadata, occurrences, samples if sample_supported else None)))
    summaries.sort(key=lambda item: (
        0 if item[0] == 'Input' else 1,
        _SUBSYSTEM_ORDER.index(item[1]) if item[1] in _SUBSYSTEM_ORDER else len(_SUBSYSTEM_ORDER),
        item[1] or '', item[2] or '', item[3] or '',
    ))
    merged = []
    for role, subsystem, operation, operation_label, group in summaries:
        key = (role, subsystem, operation, operation_label)
        if merged and (merged[-1][0], merged[-1][1], merged[-1][2], merged[-1][3]) == key:
            merged[-1][4].append(group)
        else:
            merged.append([role, subsystem, operation, operation_label, [group]])
    return TensorWorkloadSummary(
        len(forwards), input_metadata_count, output_metadata_count,
        tuple(TensorSummary(role, subsystem, operation, operation_label, tuple(groups_list))
              for role, subsystem, operation, operation_label, groups_list in merged),
    )


def _subsystem_input_parts(forwards):
    by_subsystem = {}
    for forward in forwards:
        by_subsystem.setdefault(forward.forward_subsystem, []).append(forward)
    parts = []
    for subsystem in sorted(by_subsystem, key=lambda value: (
            _SUBSYSTEM_ORDER.index(value) if value in _SUBSYSTEM_ORDER else len(_SUBSYSTEM_ORDER),
            value or '')):
        items = by_subsystem[subsystem]
        total = sum(item.inputs for item in items) if all(item.inputs is not None for item in items) else None
        parts.append((subsystem, total))
    return tuple(parts)


def workload_totals(node):
    """Combine authoritative descendant forward workloads without adding wrappers."""
    if is_forward_node(node):
        return WorkloadTotals(node.inputs, False, node.passes, False, 1)
    forwards = _forward_nodes(node, include_self=False)
    if not forwards:
        return WorkloadTotals(node.inputs, False, node.passes, False, 0)
    parts = _subsystem_input_parts(forwards)
    inputs = node.inputs
    inputs_derived = False
    if inputs is None:
        if len(parts) == 1 and parts[0][1] is not None:
            inputs = parts[0][1]
            inputs_derived = True
    passes = node.passes
    passes_derived = False
    if passes is None and all(forward.passes is not None for forward in forwards):
        passes = sum(forward.passes for forward in forwards)
        passes_derived = True
    return WorkloadTotals(inputs, inputs_derived, passes, passes_derived, len(forwards),
                          parts if inputs is None and len(parts) > 1 else ())


def format_bytes(value):
    if value is None:
        return 'Unavailable'
    if value < 1024:
        return f'{value:,} B'
    amount = float(value)
    unit = 'KiB'
    for candidate in ('KiB', 'MiB', 'GiB', 'TiB'):
        amount /= 1024
        unit = candidate
        if amount < 1024 or candidate == 'TiB':
            break
    text = f'{amount:,.2f}'.rstrip('0').rstrip('.')
    return f'{text} {unit}'


def shape_text(shape):
    if len(shape) == 1:
        return f'({shape[0]},)'
    return '(' + ', '.join(str(value) for value in shape) + ')'


def tensor_signature_text(metadata):
    parts = [f'{metadata.name} — {shape_text(metadata.shape)}', metadata.dtype]
    if metadata.layout is not None:
        parts.append(metadata.layout)
    parts.append(metadata.device)
    return ', '.join(parts)


def tensor_properties(metadata):
    """Inspector properties for one tensor; dimension fields follow its layout."""
    properties = [('Shape', shape_text(metadata.shape))]
    properties.append(('Layout', metadata.layout))
    for label, value in (('Batch size', metadata.batch_size), ('Channels', metadata.channels),
                         ('Height', metadata.height), ('Width', metadata.width)):
        if value is not None:
            properties.append((label, f'{value:,}'))
    properties.extend([
        ('Data type', metadata.dtype),
        ('Device', metadata.device),
        ('Elements', f'{metadata.elements:,}'),
        ('Logical size', format_bytes(metadata.logical_size_bytes)),
    ])
    return tuple(properties)
