"""Observation-local associations expressed as indices into the original detections.

Region boxes describe whole panels; content boxes bound their components. A grid
is a useful last-resort anchor, but cannot establish ownership of controls that
lie outside it. No proximity or class-specific numbering is used.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Sequence

from .results import Detection


_MIN_CONTAINMENT = 0.80
_MIN_ADVANTAGE = 0.20


@dataclass(frozen=True)
class GameInstance:
    anchor_index: int
    detection_indices: tuple[int, ...]


@dataclass(frozen=True)
class GameAssociation:
    games: tuple[GameInstance, ...]
    unassociated_indices: tuple[int, ...]


def _valid(box):
    x1, y1, x2, y2 = box
    return all(isfinite(v) for v in box) and x1 < x2 and y1 < y2


def _containment(inner, outer):
    width = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return (width / (inner[2] - inner[0])) * (height / (inner[3] - inner[1]))


def _center_inside(inner, outer):
    x = (inner[0] + inner[2]) / 2
    y = (inner[1] + inner[3]) / 2
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def associate_games(detections: Sequence[Detection]) -> GameAssociation:
    """Associate original indices using component containment and a clear margin.

    Fallback suppression only asks whether any higher-priority anchor contains
    the candidate meaningfully; it does not require unambiguous ownership.
    Same-class anchors are evaluated together, without duplicate suppression.
    """
    names = {'game_region', 'game_content', 'grid', 'mine_counter', 'timer', 'reset_button'}
    valid = [i for i, d in enumerate(detections) if _valid(d.box)]
    anchors = []
    for name in ('game_region', 'game_content', 'grid'):
        higher = tuple(anchors)
        anchors.extend(i for i in valid if detections[i].name == name
                       and not any(_containment(detections[i].box, detections[j].box) >= _MIN_CONTAINMENT
                                   and _center_inside(detections[i].box, detections[j].box)
                                   for j in higher))
    anchors.sort(key=lambda i: (detections[i].box[1], detections[i].box[0], i))
    members = {i: [i] for i in anchors}
    unassociated = []
    for i, detection in enumerate(detections):
        if i in members:
            continue
        if i not in valid or detection.name not in names:
            unassociated.append(i)
            continue
        scores = sorted(((_containment(detection.box, detections[j].box), j)
                         for j in anchors), reverse=True)
        if scores:
            best, winner = scores[0]
            second = scores[1][0] if len(scores) > 1 else 0.0
            if (best >= _MIN_CONTAINMENT and best - second >= _MIN_ADVANTAGE
                    and _center_inside(detection.box, detections[winner].box)):
                members[winner].append(i)
                continue
        unassociated.append(i)
    return GameAssociation(tuple(GameInstance(i, tuple(sorted(members[i]))) for i in anchors),
                           tuple(unassociated))
