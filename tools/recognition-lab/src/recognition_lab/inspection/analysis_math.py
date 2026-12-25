"""Read-only presentation arithmetic over a single original partition member."""
from typing import NamedTuple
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


class Ratios(NamedTuple):
    reason: str
    numerator: int | None = None
    local: Fraction | None = None
    weighted_numerator: int | None = None
    weighted: Fraction | None = None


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
        self.provenance = analysis.method.value.replace('_', ' ')
        self.primary_rows = [(self.names[cell], str(cell), format_probability(self.published.get(cell)),
                              self.proven.get(cell, 'Unresolved')) for cell in self.cells]
        self.histogram = [(str(k), exact(n)) for k, n in self.buckets]
        self.normalization = self.global_record.normalization if self.global_record else None
        self.z_text = exact(self.normalization)
        self.total_text = exact(self.counts.total if self.counts else None)
        self.recorded_total = exact(self.count.model_total if self.count else None)
        self.complete = bool(self.counts and self.count.status.value == 'complete')
        self.has_weights = self.complete and bool(self.buckets) and all(k in self.weights for k, _ in self.buckets)
        self.weight_rows = []
        self.contributions = []
        self.derived_z = 0 if self.has_weights else None
        for (k, n), bucket in zip(self.buckets, self.histogram):
            weight = self.weights.get(k)
            product = n * weight if weight is not None else None
            row = (*bucket, exact(weight), exact(product))
            self.weight_rows.append(row)
            if self.has_weights:
                self.derived_z += product
            ratio = (Fraction(product, self.normalization)
                     if self.complete and product is not None and self.normalization and self.normalization > 0 else None)
            self.contributions.append((*row, format_probability(ratio), exact(ratio)))

    def source(self, cell):
        probability = self.published.get(cell)
        if probability is None:
            return 'Unavailable'
        if cell in self.deduced and probability == self.deduced[cell]:
            return 'Recorded CSP deduction'
        if cell not in self.counted:
            if cell in self.proven and probability == int(self.proven[cell] == 'Mine'):
                return 'Proven before counting · rule unspecified'
            return 'Published · source unspecified'
        if self.complete and self.counts.total > 0 and self.buckets and cell in self.tallies:
            if self.provenance == 'local probability' and not self.known:
                return 'Local probability'
            if self.provenance == 'global probability' and self.has_weights and self.normalization and self.normalization > 0:
                return 'Global probability'
        return 'Published · source unspecified'

    def stages(self):
        d, c = self.deduction, self.count
        deduction = [('Search', status(d))]
        if d:
            deduction.extend([('Nodes', exact(d.nodes)), ('Search calls', exact(d.search_calls)),
                              ('Proven safe', str(len(d.safe))), ('Proven mines', str(len(d.mines)))])
        counting = [('Search', status(c))]
        if c:
            counting.extend([('Reduced variables', str(len(c.variables))), ('Reduced constraints', str(len(c.constraints))),
                             ('Nodes', exact(c.nodes)), ('Assignments', self.recorded_total)])
        counting.append(('Distribution', 'Unavailable' if not self.counts else
                         'Recorded' if self.buckets else 'Empty'))
        return deduction, counting

    def inputs(self):
        g = self.global_record
        if not g:
            return [('Weighting', 'Unavailable' if self.known else 'Unknown mine total')]
        z = g.normalization
        return [('Total mines', exact(g.total_mines)), ('Confirmed', exact(g.confirmed_mines)),
                ('Previously deduced', exact(g.deduced_mines)), ('Remaining', exact(g.remaining_mines)),
                ('Unconstrained cells', exact(g.unconstrained_count)),
                ('Normalization', 'Unavailable' if z is None else 'Zero · incompatible budget' if not z else 'Recorded'),
                ('Outside weights', 'Recorded' if self.count and self.count.outside_weights is not None else 'Unavailable')]

    def overview_properties(self):
        a = self.evidence.analysis
        constraints = self.component.constraints
        deduction, counting = self.stages()
        counting = [(label, value if len(value) <= 18 else 'See Model counting') for label, value in counting]
        return [('Component', [('Variables', str(len(self.cells))), ('Constraints', str(len(constraints))),
                               ('Clues', str(len({c.clue for c in constraints})))]),
                ('Analysis', [('Mode', a.mode.value), ('Method', self.provenance), ('Board', status(a)),
                              ('Consistency', a.consistency.value),
                              ('Published risks', str(sum(p is not None for p in self.published.values())))]),
                ('Deduction', deduction), ('Model counting', counting), ('Global weighting', self.inputs())]

    def weighting_properties(self):
        g = self.global_record
        if not g:
            return [('', self.inputs() + [('Normalization', 'Unavailable'), ('Outside weights', 'Unavailable')])]
        z = g.normalization
        rows = [('Remaining mines', 'Total − confirmed − previously deduced'),
                ('Recorded Z', self.z_text), ('Normalization', 'Z = Σₖ N(k) W(k)')]
        if self.has_weights and len(self.evidence.analysis.partition) == 1 and self.count.outside_weights:
            rows.append(('Single component', 'W(k) = C(U, R − k) · U unconstrained, R remaining'))
        rows.append(('Derived Z', exact(self.derived_z)))
        if z is not None and self.derived_z is not None and z != self.derived_z:
            rows.append(('Discrepancy', 'Derived Z differs from recorded Z'))
        if not g.unconstrained_count:
            rows.append(('Shared risk', 'Not applicable'))
        else:
            rows.append(('Shared numerator', exact(g.unconstrained_numerator)))
            ratio = Fraction(g.unconstrained_numerator, z) if z and g.unconstrained_numerator is not None else None
            rows.append(('Shared risk', exact(ratio) + ' · ' + format_probability(ratio) if ratio is not None else 'Unavailable'))
        return [('Inputs at probability time', self.inputs()), ('Weighting', rows)]

    @property
    def variable_rows(self):
        return [self.variable(cell) for cell in self.cells]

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
        if self.has_weights:
            lines.append('Derived Z = Σₖ N(k) × W(k) = ' + exact(self.derived_z))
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

    def ratios(self, cell):
        if not self.count:
            return Ratios('Not searched')
        if cell not in self.counted:
            return Ratios('Excluded from counting')
        if not self.complete:
            return Ratios(status(self.count) if self.count.status.value != 'complete' else 'Distribution unavailable')
        if not self.counts.total:
            return Ratios('Zero assignments')
        sparse = self.tallies.get(cell)
        if sparse is None or not self.buckets:
            return Ratios('Tallies unavailable')
        numerator = sum(n for _, n in sparse)
        local = Fraction(numerator, self.counts.total)
        reason = 'Complete · omitted sparse buckets are zero'
        if not self.has_weights or not self.normalization or self.normalization < 0:
            return Ratios(reason, numerator, local)
        weighted = sum(n * self.weights[k] for k, n in sparse)
        return Ratios(reason, numerator, local, weighted, Fraction(weighted, self.normalization))

    def selected_properties(self, cell):
        if cell is None:
            return [], [], []
        name, coordinate, deduction, counted, fraction, risk, proven = self.variable(cell)
        published = self.published.get(cell)
        reason, numerator, local, weighted_numerator, weighted = self.ratios(cell)
        derived = weighted if self.known else local
        discrepancy = published is not None and derived is not None and published != derived
        comparison = 'Unavailable'
        if local is not None and weighted is not None:
            difference = (weighted - local) * 100
            units = round(abs(difference) * 100)
            sign = '-' if difference < 0 else '+' if difference > 0 else ''
            comparison = f'{sign}{units // 100}.{units % 100:02} pp · exact {exact(difference)} pp'
        results = [('Published', risk), ('Published fraction', fraction), ('Source', self.source(cell)),
                   ('Board result', proven), ('Local · derived', format_probability(local)),
                   ('Global · derived', format_probability(weighted)), ('Global − local', comparison),
                   ('Evidence', reason)]
        if self.known and weighted is None:
            results.append(('Global weighting', 'Unavailable'))
        if discrepancy:
            results.append(('Inconsistent evidence', 'Published probability remains authoritative'))
        local_rows = [('Local probability', 'P_local(x) = Σₖ Nₓ(k) / Σₖ N(k)'),
                      ('Mine assignments', exact(numerator)), ('Assignments', self.total_text if local is not None else 'Unavailable'),
                      ('Local fraction', exact(local)), ('Local risk', format_probability(local)), ('Evidence', reason)]
        global_rows = [('Global probability', 'P_global(x) = Σₖ Nₓ(k) W(k) / Z'),
                       ('Weighted numerator', exact(weighted_numerator)),
                       ('Z', self.z_text),
                       ('Global fraction', exact(weighted))]
        identity = [('Original variable', f'Component {self.index + 1} · {name} {coordinate}'),
                    ('Deduction', deduction), ('Counted', counted)]
        if self.count:
            local_rows.append(('Recorded total', self.recorded_total))
        return (identity + results + local_rows[:4] + global_rows, local_rows,
                results + (global_rows if self.known else local_rows[:4]))

    def tally_rows(self, cell):
        sparse = self.tallies.get(cell) if cell in self.counted else None
        tally = dict(sparse) if sparse is not None else None
        return [(*bucket, exact(tally.get(k, 0)) if tally is not None else 'Unavailable')
                for (k, _), bucket in zip(self.buckets, self.histogram)]

    def selected(self, cell):
        """Compatibility text for callers of the original presentation API."""
        rows = self.tally_rows(cell)
        if cell is None:
            return rows, 'Select a variable.', 'Select a variable.'
        name = self.names[cell]
        published = self.published.get(cell)
        conclusion = f'{name} {cell} · Published {exact(published)} ({format_probability(published)})'
        result = self.ratios(cell)
        if result.local is None:
            return rows, result.reason, conclusion + ' · Derivation unavailable · ' + result.reason
        detail = f'{name} · Σₖ Nₓ(k) / Σₖ N(k) = {exact(result.numerator)} / {self.total_text} = {exact(result.local)}'
        derived = result.weighted if self.known else result.local
        if derived is None:
            return rows, detail, conclusion + ' · Global derivation unavailable'
        numerator = result.weighted_numerator if self.known else result.numerator
        denominator = self.z_text if self.known else self.total_text
        conclusion += f' · {exact(numerator)} / {denominator} = {exact(derived)} ({format_probability(derived)})'
        if published is not None and derived != published:
            conclusion += ' · Inconsistent evidence · Published probability remains authoritative.'
        return rows, detail, conclusion
