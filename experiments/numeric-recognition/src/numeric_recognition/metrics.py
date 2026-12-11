"""Sequence-level metrics with deterministic minimum-edit alignments."""

import re

from .labels import CHARACTERS, encode_text


def align_text(target: str, prediction: str) -> list[tuple[str, str]]:
    """Levenshtein alignment; empty strings denote gaps, not CTC blanks.

    Ties prefer a diagonal step, then deletion, then insertion.
    """
    encode_text(target)
    encode_text(prediction)
    n, m = len(target), len(prediction)
    costs = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        costs[i][0] = i
    for j in range(m + 1):
        costs[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            costs[i][j] = min(costs[i-1][j-1] + (target[i-1] != prediction[j-1]),
                              costs[i-1][j] + 1, costs[i][j-1] + 1)
    pairs = []
    i, j = n, m
    while i or j:
        if i and j and costs[i][j] == costs[i-1][j-1] + (target[i-1] != prediction[j-1]):
            pairs.append((target[i-1], prediction[j-1]))
            i, j = i-1, j-1
        elif i and costs[i][j] == costs[i-1][j] + 1:
            pairs.append((target[i-1], ''))
            i -= 1
        else:
            pairs.append(('', prediction[j-1]))
            j -= 1
    return pairs[::-1]


def displayed_value(text: str, component: str, style: str) -> int | None:
    """Interpret displayed values only for metrics, without changing labels."""
    if component == 'mine_counter':
        return int(text) if re.fullmatch(r'-?[0-9]+', text) else None
    if component != 'timer':
        raise ValueError(f'Unknown numeric component: {component!r}')
    if style in ('microsoft', 'rounded'):
        match = re.fullmatch(r'([0-9]+):([0-5][0-9])', text)
        return int(match[1]) * 60 + int(match[2]) if match else None
    return int(text) if re.fullmatch(r'[0-9]+', text) else None


class SequenceMetrics:
    """Accumulate counts globally; CER uses total reference characters."""

    def __init__(self):
        self.samples = self.correct = self.characters = self.empty = 0
        self.value_correct = self.value_invalid = 0
        self.insertions = self.deletions = self.substitutions = 0
        self.labels = (*CHARACTERS, '')
        self.indices = {label: i for i, label in enumerate(self.labels)}
        self.confusion = [[0] * len(self.labels) for _ in self.labels]

    def update(self, target: str, prediction: str, record: dict) -> None:
        pairs = align_text(target, prediction)
        # Compare with the displayed value, not the original (possibly capped) time.
        value = displayed_value(target, record['component'], record['style'])
        if value is None:
            raise ValueError('Invalid reference transcription for value metric')
        predicted = displayed_value(prediction, record['component'], record['style'])
        self.samples += 1
        self.correct += target == prediction
        self.characters += len(target)
        self.empty += not prediction
        self.value_correct += predicted == value
        self.value_invalid += predicted is None
        for a, b in pairs:
            self.confusion[self.indices[a]][self.indices[b]] += 1
            self.insertions += not a
            self.deletions += not b
            self.substitutions += bool(a and b and a != b)

    def to_dict(self) -> dict:
        if not self.samples or not self.characters:
            raise ValueError('Metrics require nonempty numeric supervision')
        errors = self.insertions + self.deletions + self.substitutions
        return dict(samples=self.samples, correct_sequences=self.correct,
                    sequence_accuracy=self.correct / self.samples,
                    reference_characters=self.characters, character_errors=errors,
                    cer=errors / self.characters, insertions=self.insertions,
                    deletions=self.deletions, substitutions=self.substitutions,
                    insertion_rate=self.insertions / self.characters,
                    deletion_rate=self.deletions / self.characters,
                    substitution_rate=self.substitutions / self.characters,
                    empty_predictions=self.empty, numeric_value_accuracy=self.value_correct / self.samples,
                    invalid_value_predictions=self.value_invalid,
                    confusion_labels=list(self.labels), confusion_matrix=self.confusion)
