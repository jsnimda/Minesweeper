"""Inspector rows for the original partition and its two search stages."""
from itertools import islice

from .analysis_math import exact
from .component_names import variable_names
from .inspector import _section


def _status(value):
    return value.value.replace('_', ' ')


def _preview(values, count):
    text = ', '.join(islice(values, 12))
    return f'{text} … (+{count - 12})' if count > 12 else text


def _aggregate(analysis):
    partition = analysis.partition
    sizes = [len(c.variables) for c in partition or ()]
    pairs = [
        ('Components', len(partition) if partition is not None else None),
        ('Original variables', sum(sizes) if partition is not None else None),
        ('Original constraints', sum(len(c.constraints) for c in partition) if partition is not None else None),
        ('Smallest component (variables)', min(sizes, default=None)),
        ('Largest component (variables)', max(sizes, default=None)),
    ]
    for label, records in [('Deduction', analysis.components), ('Counting', analysis.counting)]:
        pairs.extend([
            (f'{label} searched', len(records) if partition is not None else None),
            (f'{label} completed', sum(r.status.value == 'complete' for r in records)
             if partition is not None else None),
        ])
    return _section('Constraint components', pairs)


def solver_sections(identity, evidence):
    analysis = evidence.analysis
    partition = analysis.partition
    if identity.kind == 'solver':
        return (_section('Solver analysis', [
            ('Mode', _status(analysis.mode)), ('Method', _status(analysis.method)),
            ('Completion', _status(analysis.status)), ('Consistency', _status(analysis.consistency)),
            ('Proven safe cells', len(analysis.safe)), ('Proven mines', len(analysis.mines)),
            ('Unresolved', len(analysis.unresolved)), ('Search nodes', analysis.nodes),
            ('Search calls', analysis.search_calls), ('Total mines', evidence.mine_count.total),
            ('Constraint components', len(partition) if partition is not None else None),
            ('Contradictions', _preview(iter(analysis.contradictions), len(analysis.contradictions))
             if analysis.contradictions else 'None recorded'),
        ]),)
    if identity.kind == 'components':
        return (_aggregate(analysis),)

    index = identity.subindex
    component = partition[index]
    deduction = analysis.components[index] if index < len(analysis.components) else None
    counting = next((record for record in analysis.counting if record.partition_index == index), None)
    names = variable_names(component.variables)
    clues = tuple(dict.fromkeys(c.clue for c in component.constraints))
    structure = _section('Structure', [
        ('Component', index + 1), ('Original variables', len(names)),
        ('Original constraints', len(component.constraints)), ('Direct contributing clues', len(clues)),
        ('Variables (row, column)', _preview((f'{name} {cell}' for cell, name in names.items()), len(names))),
        ('Clue origins (row, column)', _preview(map(str, clues), len(clues))),
        ('Original membership', _preview(
            (f'{c.clue} → ' + _preview((names[v] for v in sorted(c.cells)), len(c.cells))
             for c in component.constraints), len(component.constraints))),
    ])
    return structure, _section('Deduction', [
        ('Status', _status(deduction.status) if deduction else 'Not searched'),
        ('Proven safe cells', len(deduction.safe) if deduction else None),
        ('Proven mines', len(deduction.mines) if deduction else None),
        ('Search nodes', deduction.nodes if deduction else None),
        ('Search calls', deduction.search_calls if deduction else None),
    ]), _section('Probability counting', [
        ('Status', _status(counting.status) if counting else 'Not searched'),
        ('Remaining variables', len(counting.variables) if counting else None),
        ('Constraints', len(counting.constraints) if counting else None),
        ('Local satisfying assignments', exact(counting.model_total) if counting else None),
        ('Search nodes', counting.nodes if counting else None),
    ])
