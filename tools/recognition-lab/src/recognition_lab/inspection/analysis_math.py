"""Read-only presentation arithmetic over a single original partition member."""
import logging
from fractions import Fraction

from ..solver_probability import format_probability
from .component_names import variable_names


def exact(value):
    if value is None:
        return 'Unavailable'
    if isinstance(value, Fraction):
        return f'{exact(value.numerator)}/{exact(value.denominator)}' if value.denominator != 1 else exact(value.numerator)
    try:
        return str(value)
    except ValueError:
        return hex(value)


def status(record):
    return record.status.value.replace('_', ' ') if record else 'Not searched'


def expression(terms, total, notation, size):
    if size > 8:
        return f'Σₖ {notation} = {exact(total)}'
    return ' + '.join(terms) + ' = ' + exact(total)


class ComponentMath:
    def __init__(self, evidence, index):
        self.evidence = evidence
        self.index = index
        analysis = evidence.analysis
        self.component = analysis.partition[index]
        self.names = variable_names(self.component.variables)
        self.cells = tuple(self.names)
        self.rows = {cell: row for row, cell in enumerate(self.cells)}
        self.deduction = analysis.components[index] if index < len(analysis.components) else None
        self.count = next((c for c in analysis.counting if c.partition_index == index), None)
        self.counted = set(self.count.variables) if self.count else set()
        self.counts = self.count.counts if self.count and self.count.status.value != 'budget_exhausted' else None
        self.buckets = self.counts.by_mines if self.counts else ()
        self.tallies = dict(self.counts.cell_mine_counts) if self.counts else {}
        self.weights = dict(self.count.outside_weights or ()) if self.count else {}
        self.global_record = analysis.global_weighting
        self.known = (self.global_record is not None or
                      getattr(evidence.logical_board, 'total_mines', None) is not None or
                      analysis.method.value == 'global_probability')
        self.published = {cell: probability for cell, probability in analysis.probabilities or ()
                          if cell in self.names}
        self.proven = {cell: 'Safe' for cell in analysis.safe if cell in self.names}
        self.proven.update((cell, 'Mine') for cell in analysis.mines if cell in self.names)
        self.deduced = {}
        if self.deduction:
            self.deduced.update(dict.fromkeys(self.deduction.safe, 0))
            self.deduced.update(dict.fromkeys(self.deduction.mines, 1))
        self.deduction_cells = tuple(c for c in self.cells if c in self.deduced)
        self.deduction_rows = {cell: row for row, cell in enumerate(self.deduction_cells)}
        self.variable_rows = [self.variable(cell) for cell in self.cells]
        self.histogram = [(str(k), exact(n)) for k, n in self.buckets]
        self.weight_rows = [(str(k), exact(n), exact(self.weights.get(k)),
                             exact(n * self.weights[k]) if k in self.weights else 'Unavailable')
                            for k, n in self.buckets]

    def variable(self, cell):
        probability = self.published.get(cell)
        deduction = f'{self.names[cell]} = {self.deduced[cell]}' if cell in self.deduced else (
            'None recorded' if self.deduction else 'Not searched')
        counted = ('Yes' if cell in self.counted else 'Not counted') if self.count else 'Not searched'
        return (self.names[cell], str(cell), deduction, counted, exact(probability),
                format_probability(probability), self.proven.get(cell, 'Unresolved'))

    def equations(self, constraints):
        board = self.evidence.logical_board
        for constraint in constraints:
            row, col = constraint.clue
            clue = None
            if board and 0 <= row < board.rows and 0 <= col < board.columns:
                clue = board.cells[row][col]
            lhs = ' + '.join(self.names[c] for c in sorted(constraint.cells)) or '0'
            yield (f'{lhs} = {constraint.mines}', str(constraint.clue),
                   exact(clue if clue is not None and clue >= 0 else None),
                   str(constraint.mines), str(len(constraint.cells)))

    def deduction_summary(self):
        d = self.deduction
        if not d:
            return 'Deduction · Not searched'
        outcome = f'{len(d.safe)} safe, {len(d.mines)} mines'
        if d.status.value == 'complete' and not self.deduced:
            outcome = 'No new deductions'
        return f'Deduction · {status(d)} · {outcome} · {exact(d.nodes)} nodes · {exact(d.search_calls)} calls'

    def counting_summary(self):
        c = self.count
        if not c:
            return 'Counting · Not searched'
        return (f'Counting · {status(c)} · {len(c.variables)} reduced variables · '
                f'{len(c.constraints)} reduced constraints · {exact(c.nodes)} nodes\n'
                f'Local satisfying assignments · {exact(c.model_total)}')

    def overview(self):
        constraints = self.component.constraints
        clues = len({c.clue for c in constraints})
        g = self.global_record
        weighting = f'Z = {exact(g.normalization)}' if g else 'Unavailable' if self.known else 'Unknown mine total'
        return (f'Original component · {len(self.cells)} variables · {len(constraints)} constraints · {clues} clues\n'
                f'{self.deduction_summary()}\n{self.counting_summary()}\nGlobal weighting · {weighting}\n\n'
                'Recorded results and search statistics describe this component. Board status appears above. '
                'Products, sums and ratios are derived from the recorded counts.')

    def weighting(self):
        g = self.global_record
        if not g:
            if self.known:
                if self.evidence.analysis.method.value == 'global_probability':
                    return 'Known mine total · Global weighting unavailable. No weighting record for this analysis.'
                return 'Known mine total · Analysis ended before global weighting.'
            return ('Unknown mine total · Completed local probabilities use uniform satisfying assignments. '
                    'Outside weights, global normalization and unconstrained probabilities are unavailable.')
        z = g.normalization
        numerator = g.unconstrained_numerator
        lines = [
            'Recorded at probability time · Confirmed mines exclude ordinary flags.',
            f'Remaining mines = Total mines − Confirmed mines − Previously deduced mines\n'
            f'{exact(g.remaining_mines)} = {exact(g.total_mines)} − {exact(g.confirmed_mines)} − {exact(g.deduced_mines)}',
            f'Unconstrained unresolved cells · {exact(g.unconstrained_count)}',
            f'Recorded normalization Z = {exact(z)}',
        ]
        if z is None:
            lines.append('Global weighting incomplete · Normalization unavailable.')
        if z == 0:
            lines.append('No compatible arrangement for the global mine budget.')
        if self.buckets and all(k in self.weights for k, _ in self.buckets):
            total = sum(n * self.weights[k] for k, n in self.buckets)
            terms = [f'{exact(n)} × {exact(self.weights[k])}' for k, n in self.buckets[:8]]
            lines.append('Derived Z = ' + expression(terms, total, 'N(k) × W(k)', len(self.buckets)))
        else:
            lines.append('Component weighting unavailable.')
        if not g.unconstrained_count:
            lines.append('Shared unconstrained probability · Not applicable')
        else:
            lines.append(f'Recorded shared numerator · {exact(numerator)}')
            if numerator is not None and z and z > 0:
                ratio = Fraction(numerator, z)
                lines.append(f'Shared probability · {exact(numerator)} / {exact(z)} = '
                             f'{exact(ratio)} ({format_probability(ratio)})')
            else:
                lines.append('Shared probability · Unavailable')
        return '\n'.join(lines)

    def selected(self, cell):
        """Build only the selected variable's sparse tally column and arithmetic."""
        rows = []
        sparse = self.tallies.get(cell) if cell in self.counted else None
        tally = dict(sparse) if sparse is not None else None
        for (k, _), bucket in zip(self.buckets, self.histogram):
            rows.append((*bucket, exact(tally.get(k, 0)) if tally is not None else 'Unavailable'))
        if cell is None:
            return rows, 'Select a variable.', 'Select a variable.'
        name = self.names[cell]
        published = self.published.get(cell)
        conclusion = f'{name} {cell} · Published {exact(published)} ({format_probability(published)})'
        if cell in self.proven:
            conclusion += f' · Board result {self.proven[cell]}'
        if cell in self.deduced:
            conclusion += f'\nRecorded deduction · {name} = {self.deduced[cell]}'
        if cell not in self.counted:
            reason = 'Variable excluded from reduced counting.' if self.count else 'Counting not searched.'
        elif self.counts is None:
            reason = 'Completed distribution unavailable.'
        elif self.counts.total <= 0 or not self.buckets or self.count.status.value != 'complete':
            reason = 'No positive completed local model total.'
        elif tally is None:
            reason = 'Completed tallies unavailable.'
        else:
            local = sum(tally.get(k, 0) for k, _ in self.buckets)
            denominator = self.counts.total
            ratio = Fraction(local, denominator)
            detail = f'{name} · Local uniform ratio Σₖ Nₓ(k) / local total = {exact(local)} / {exact(denominator)} = {exact(ratio)}'
            if self.known:
                detail += '\nGlobal weighting can change this ratio.'
                g = self.global_record
                if not g or not g.normalization or g.normalization < 0 or any(k not in self.weights for k, _ in self.buckets):
                    return rows, detail, conclusion + '\nGlobal derivation unavailable.'
                denominator = g.normalization
                numerator = sum(tally.get(k, 0) * self.weights[k] for k, _ in self.buckets)
                terms = [f'{exact(tally.get(k, 0))} × {exact(self.weights[k])}' for k, _ in self.buckets[:8]]
                notation = 'Nₓ(k) × W(k)'
            else:
                numerator = local
                terms = [exact(tally.get(k, 0)) for k, _ in self.buckets[:8]]
                notation = 'Nₓ(k)'
            if self.evidence.analysis.consistency.value == 'contradictory':
                return rows, detail, conclusion + '\nBoard contradiction · Probability derivation unavailable.'
            if published is None:
                return rows, detail, conclusion + '\nPublished probability unavailable.'
            derived = Fraction(numerator, denominator)
            conclusion += (f'\nP({name} = 1) = Σₖ {notation} / {"Z" if self.known else "local total"}'
                           f'\nDerived numerator · {expression(terms, numerator, notation, len(self.buckets))}\n'
                           f'P({name} = 1) = {exact(numerator)} / {exact(denominator)} = '
                           f'{exact(derived)} ({format_probability(derived)})')
            if derived != published:
                logging.getLogger(__name__).warning('Probability mismatch for component %d, cell %s', self.index, cell)
                conclusion += '\nInconsistent evidence · Published probability remains authoritative.'
            return rows, detail, conclusion
        return rows, reason, conclusion + '\nDerivation unavailable · ' + reason
