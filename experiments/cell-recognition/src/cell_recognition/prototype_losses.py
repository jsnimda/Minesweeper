"""Standalone supervised objectives for adaptive surface prototypes.

Pass cached surface features and the output of ``model.classify_features``;
no image encoding is performed here. Sampling uses a private CPU generator.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .labels import CONTENT_CLASSES, SURFACE_CLASSES
from .models.adaptive_surface_proto import AdaptiveSurfaceProtoNet, PrototypeOutput, _normalize_surface
from .models.board_context import _validate_offsets


@dataclass(frozen=True)
class PrototypeLossWeights:
    content: float = 1.0
    pass1_surface: float = 1.0
    pass2_surface: float = 1.0
    local_surface: float = 0.25
    relation: float = 0.5
    metric: float = 0.25


@dataclass(frozen=True)
class LossComponent:
    mean: Tensor | None
    sum: Tensor
    count: int


@dataclass(frozen=True)
class PrototypeLoss:
    loss: Tensor
    content: LossComponent
    pass1_surface: LossComponent
    pass2_surface: LossComponent
    local_surface: LossComponent
    relation: LossComponent
    metric: LossComponent
    # Global packed indices, and same-surface labels, for auditing sampling.
    pair_indices: Tensor
    pair_targets: Tensor
    # Relation example types: 0 cell/cell, 1 cell/mean, 2 mean/mean.
    relation_targets: Tensor
    relation_kinds: Tensor


def _category(content: int) -> int:
    return 0 if content == 0 else (1 if 1 <= content <= 8 else 2)


def _draw_pairs(groups: dict[tuple[int, int], list[int]], limit: int,
                generator: torch.Generator) -> list[tuple[int, int, int]]:
    """Draw balanced pairs, cycling available category combinations without N² work."""
    keys = sorted(groups)
    combinations = [[], []]
    for i, a in enumerate(keys):
        for b in keys[i:]:
            if a == b and len(groups[a]) < 2:
                continue
            combinations[int(a[0] == b[0])].append((a, b))
    if not limit or not any(combinations):
        return []
    counts = [limit // 2, limit // 2]
    if not combinations[0]:
        counts = [0, limit]
    elif not combinations[1]:
        counts = [limit, 0]
    else:
        counts[1] += limit % 2
    result = []
    for label, count in enumerate(counts):
        combos = combinations[label]
        if not combos:
            continue
        order = torch.randperm(len(combos), generator=generator).tolist()
        for i in range(count):
            a, b = combos[order[i % len(order)]]
            left, right = groups[a], groups[b]
            x = int(torch.randint(len(left), (), generator=generator))
            if a == b:
                y = int(torch.randint(len(right) - 1, (), generator=generator))
                y += y >= x
            else:
                y = int(torch.randint(len(right), (), generator=generator))
            result.append((left[x], right[y], label))
    return result


def prototype_loss(
    model: AdaptiveSurfaceProtoNet, output: PrototypeOutput, surface_features: Tensor,
    surface: Tensor, content: Tensor, surface_valid: Tensor, extraction_valid: Tensor,
    board_offsets: Tensor, *, weights: PrototypeLossWeights = PrototypeLossWeights(),
    supervise_pass2: bool = True, max_pairs_per_board: int = 128,
    metric_margin: float = 1.0, seed: int = 0,
) -> PrototypeLoss:
    """Compute classification and balanced board-local relation/metric losses.

    Pairs are sampled with replacement from supervised cells, cycling content
    categories (blank, digit, other). Each pair contains distinct cells. The
    cap is per board; fixed-size pure groups also provide cell/mean and
    mean/mean examples. Relation examples are balanced after sampling when
    both labels exist. ``seed`` makes the sampling independent of global RNG.
    Missing components have a zero sum, count zero, and mean None.
    """
    if max_pairs_per_board < 0 or metric_margin < 0:
        raise ValueError("Pair cap and metric margin must be nonnegative")
    if surface_features.ndim != 2 or surface_features.shape[1] != 64 or not surface_features.is_floating_point():
        raise ValueError("Expected floating-point surface features with shape (N, 64)")
    n = surface_features.shape[0]
    offsets = _validate_offsets(board_offsets, n)
    for name, value, dtype in (("surface", surface, torch.int64), ("content", content, torch.int64),
                               ("surface_valid", surface_valid, torch.bool),
                               ("extraction_valid", extraction_valid, torch.bool)):
        if value.shape != (n,) or value.dtype != dtype:
            raise ValueError(f"Expected {name} with shape (N,) and dtype {dtype}")
    device = surface_features.device
    logits = (output.content_logits, output.pass1_surface_logits, output.surface_logits, output.local_surface_logits)
    if any(x.device != device or not x.is_floating_point() or x.shape != (n, classes)
           for x, classes in zip(logits, (len(CONTENT_CLASSES), 2, 2, 2))):
        raise ValueError("Expected aligned floating-point logits and surface features on the same device")
    c = content.to(device)
    s = surface.to(device)
    valid = extraction_valid.to(device)
    sv = valid & surface_valid.to(device)
    if ((c[valid] < 0) | (c[valid] >= len(CONTENT_CLASSES))).any().item():
        raise ValueError("Supervised content targets must be canonical class IDs")
    if ((s[sv] < 0) | (s[sv] >= len(SURFACE_CLASSES))).any().item():
        raise ValueError("Supervised surface targets must be canonical class IDs")

    def classification(prediction: Tensor, target: Tensor, mask: Tensor, enabled: bool = True) -> LossComponent:
        count = int(mask.sum().item()) if enabled else 0
        total = (F.cross_entropy(prediction[mask].float(), target[mask], reduction="sum")
                 if count else prediction.float().sum() * 0)
        return LossComponent(total / count if count else None, total, count)

    content_loss = classification(logits[0], c, valid)
    pass1_loss = classification(logits[1], s, sv)
    pass2_loss = classification(logits[2], s, sv, supervise_pass2)
    local_loss = classification(logits[3], s, sv)
    normalized = _normalize_surface(surface_features).float()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    surface_cpu, content_cpu, mask_cpu = s.detach().cpu(), c.detach().cpu(), sv.detach().cpu()
    pairs: list[tuple[int, int, int]] = []
    examples: list[tuple[Tensor, Tensor, int, int]] = []
    for start, end in zip(offsets, offsets[1:]):
        groups: dict[tuple[int, int], list[int]] = {}
        for index in range(start, end):
            if mask_cpu[index]:
                key = (int(surface_cpu[index]), _category(int(content_cpu[index])))
                groups.setdefault(key, []).append(index)
        board_pairs = _draw_pairs(groups, max_pairs_per_board, generator)
        pairs.extend(board_pairs)
        # Reference pools are ground-truth pure and bounded independently of board size.
        pools = {}
        for key, indices in groups.items():
            order = torch.randperm(len(indices), generator=generator)[:32].tolist()
            pools[key] = [indices[i] for i in order]
        for a, b, label in board_pairs:
            examples.append((normalized[a], normalized[b], label, 0))
            key = (int(surface_cpu[b]), _category(int(content_cpu[b])))
            refs = [index for index in pools[key] if index != a]
            if refs:
                examples.append((normalized[a], normalized[refs].mean(dim=0), label, 1))
        # Distinct pure groups; self-group comparisons use disjoint halves.
        keys = sorted(pools) if max_pairs_per_board else []
        for i, a in enumerate(keys):
            for b in keys[i:]:
                left, right = pools[a], pools[b]
                if a == b:
                    if len(left) < 2:
                        continue
                    left, right = left[::2], left[1::2]
                examples.append((normalized[left].mean(dim=0), normalized[right].mean(dim=0),
                                 int(a[0] == b[0]), 2))

    pair_indices = torch.tensor([(a, b) for a, b, _ in pairs], dtype=torch.long, device=device).reshape(-1, 2)
    pair_targets = torch.tensor([label for _, _, label in pairs], dtype=torch.float32, device=device)
    if pairs:
        distances = torch.linalg.vector_norm(normalized[pair_indices[:, 0]] - normalized[pair_indices[:, 1]], dim=1)
        metric_values = torch.where(pair_targets.bool(), distances.square(), (metric_margin - distances).clamp_min(0).square())
        metric_sum = metric_values.sum()
    else:
        metric_sum = normalized.sum() * 0
    metric = LossComponent(metric_sum / len(pairs) if pairs else None, metric_sum, len(pairs))

    # Keep equal numbers of same/different examples when both exist.
    by_label = [[i for i, example in enumerate(examples) if example[2] == label] for label in (0, 1)]
    if all(by_label):
        count = min(map(len, by_label))
        chosen = [indices[j] for indices in by_label
                  for j in torch.randperm(len(indices), generator=generator)[:count].tolist()]
    else:
        chosen = by_label[0] + by_label[1]
    relation_targets = torch.tensor([examples[i][2] for i in chosen], dtype=torch.float32, device=device)
    relation_kinds = torch.tensor([examples[i][3] for i in chosen], dtype=torch.long, device=device)
    if chosen:
        differences = torch.stack([(examples[i][0] - examples[i][1]).abs() for i in chosen])
        relation_dtype = next(model.relation.parameters()).dtype
        relation_logits = model.relation(differences.to(relation_dtype)).squeeze(-1).float()
        relation_sum = F.binary_cross_entropy_with_logits(relation_logits, relation_targets, reduction="sum")
    else:
        relation_sum = normalized.sum() * 0
    relation = LossComponent(relation_sum / len(chosen) if chosen else None, relation_sum, len(chosen))
    components = (content_loss, pass1_loss, pass2_loss, local_loss, relation, metric)
    factors = (weights.content, weights.pass1_surface, weights.pass2_surface, weights.local_surface,
               weights.relation, weights.metric)
    total = sum((part.mean if part.mean is not None else part.sum) * factor
                for part, factor in zip(components, factors))
    return PrototypeLoss(total, *components, pair_indices, pair_targets, relation_targets, relation_kinds)


@dataclass(frozen=True)
class DirectPrototypeLoss:
    """Direct objective and auditable board-local reference assignments.

    Group order is revealed digits, revealed blanks, unrevealed blanks.
    Relation means balance labels independently within each component; the
    overall relation mean is the sum of the available component means.
    """
    loss: Tensor
    content: LossComponent
    pass1_surface: LossComponent
    pass2_surface: LossComponent
    local_surface: LossComponent
    relation: LossComponent
    metric: LossComponent
    cell_relation: LossComponent
    consistency: LossComponent
    reference_mask: Tensor  # (N, 3)
    cell_targets: Tensor
    cell_valid: Tensor  # (N, 3), after leave-one-out
    consistency_targets: Tensor
    consistency_valid: Tensor  # (boards, 3), pairs (0,1), (0,2), (1,2)


def direct_prototype_loss(
    model: AdaptiveSurfaceProtoNet, output: PrototypeOutput, surface_features: Tensor,
    surface: Tensor, content: Tensor, surface_valid: Tensor, extraction_valid: Tensor,
    board_offsets: Tensor, *, weights: PrototypeLossWeights = PrototypeLossWeights(),
    supervise_pass2: bool = True, seed: int = 0, reference_limit: int = 32,
    consistency_weight: float = 1.0,
) -> DirectPrototypeLoss:
    """Supervise every valid cell against up to three pure board prototypes.

    A private CPU RNG ranks eligible references; at most 32 per group are
    selected without replacement. Other content classes can be queries but
    never references. Singleton references cannot compare with themselves.
    """
    if surface_features.ndim != 2 or surface_features.shape[1] != 64 or not surface_features.is_floating_point():
        raise ValueError("Expected floating-point surface features with shape (N, 64)")
    if type(reference_limit) is not int or not 1 <= reference_limit <= 32:
        raise ValueError("reference_limit must be an integer from 1 to 32")
    if type(consistency_weight) not in (int, float) or not 0 <= consistency_weight < float("inf"):
        raise ValueError("consistency_weight must be finite and nonnegative")
    n = surface_features.shape[0]
    offsets = _validate_offsets(board_offsets, n)
    for name, value, dtype in (("surface", surface, torch.int64), ("content", content, torch.int64),
                               ("surface_valid", surface_valid, torch.bool),
                               ("extraction_valid", extraction_valid, torch.bool)):
        if value.shape != (n,) or value.dtype != dtype:
            raise ValueError(f"Expected {name} with shape (N,) and dtype {dtype}")
    device = surface_features.device
    logits = (output.content_logits, output.pass1_surface_logits, output.surface_logits, output.local_surface_logits)
    if any(x.device != device or not x.is_floating_point() or x.shape != (n, classes)
           for x, classes in zip(logits, (len(CONTENT_CLASSES), 2, 2, 2))):
        raise ValueError("Expected aligned floating-point logits and surface features on the same device")
    c, s = content.to(device), surface.to(device)
    valid = extraction_valid.to(device)
    sv = valid & surface_valid.to(device)
    if ((c[valid] < 0) | (c[valid] >= len(CONTENT_CLASSES))).any().item():
        raise ValueError("Supervised content targets must be canonical class IDs")
    if ((s[sv] < 0) | (s[sv] >= len(SURFACE_CLASSES))).any().item():
        raise ValueError("Supervised surface targets must be canonical class IDs")

    def classification(prediction: Tensor, target: Tensor, mask: Tensor, enabled: bool = True) -> LossComponent:
        count = int(mask.sum().item()) if enabled else 0
        total = (F.cross_entropy(prediction[mask].float(), target[mask], reduction="sum")
                 if count else prediction.float().sum() * 0)
        return LossComponent(total / count if count else None, total, count)

    content_loss = classification(logits[0], c, valid)
    pass1_loss = classification(logits[1], s, sv)
    pass2_loss = classification(logits[2], s, sv, supervise_pass2)
    local_loss = classification(logits[3], s, sv)
    z = _normalize_surface(surface_features).float()
    boards = len(offsets) - 1
    board = torch.repeat_interleave(torch.arange(boards, device=device),
                                    torch.tensor([b - a for a, b in zip(offsets, offsets[1:])], device=device))
    eligible = torch.stack((sv & (s == 1) & (c >= 1) & (c <= 8),
                            sv & (s == 1) & (c == 0), sv & (s == 0) & (c == 0)), dim=1)
    # Random permutation followed by a stable sort gives a random ordering
    # within each board/group, without a loop over cells or reference groups.
    candidates = eligible.nonzero(as_tuple=False)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    permutation = torch.randperm(candidates.shape[0], generator=generator).to(device)
    candidates = candidates[permutation]
    keys = board[candidates[:, 0]] * 3 + candidates[:, 1]
    order = torch.argsort(keys, stable=True)
    candidates, keys = candidates[order], keys[order]
    positions = torch.arange(keys.numel(), device=device)
    starts = torch.where(torch.cat((torch.ones(1, dtype=torch.bool, device=device), keys[1:] != keys[:-1]))[:keys.numel()], positions, 0)
    ranks = positions - torch.cummax(starts, dim=0).values
    chosen = candidates[ranks < reference_limit]
    refs = torch.zeros((n, 3), dtype=torch.bool, device=device)
    refs[chosen[:, 0], chosen[:, 1]] = True
    flat_keys = board[chosen[:, 0]] * 3 + chosen[:, 1]
    sums = z.new_zeros((boards * 3, 64)).index_add(0, flat_keys, z[chosen[:, 0]]).reshape(boards, 3, 64)
    counts = torch.zeros(boards * 3, dtype=torch.long, device=device).index_add(
        0, flat_keys, torch.ones_like(flat_keys)).reshape(boards, 3)
    remaining = counts[board] - refs.long()
    cell_valid = sv[:, None] & (remaining > 0)
    means = (sums[board] - refs.unsqueeze(-1) * z[:, None, :]) / remaining.clamp_min(1).unsqueeze(-1)
    cell_targets = (s[:, None] == torch.tensor([1, 1, 0], device=device)).expand(n, 3)
    pairs = torch.tensor([[0, 1], [0, 2], [1, 2]], device=device)
    proto = sums / counts.clamp_min(1).unsqueeze(-1)
    consistency_valid = (counts[:, pairs[:, 0]] > 0) & (counts[:, pairs[:, 1]] > 0)
    group_surface = torch.tensor([1, 1, 0], device=device)
    consistency_targets = (group_surface[pairs[:, 0]] == group_surface[pairs[:, 1]]).expand(boards, 3)
    differences = torch.cat(((z[:, None, :] - means).abs()[cell_valid],
                             (proto[:, pairs[:, 0]] - proto[:, pairs[:, 1]]).abs()[consistency_valid]))
    cell_count = int(cell_valid.sum().item())
    consistency_count = int(consistency_valid.sum().item())
    targets = torch.cat((cell_targets[cell_valid], consistency_targets[consistency_valid])).float()
    if differences.shape[0]:
        relation_dtype = next(model.relation.parameters()).dtype
        scores = model.relation(differences.to(relation_dtype)).squeeze(-1).float()
        values = F.binary_cross_entropy_with_logits(scores, targets, reduction="none")
    else:
        values = z.new_empty((0,))

    def balanced(values: Tensor, labels: Tensor) -> LossComponent:
        count = values.numel()
        if not count:
            return LossComponent(None, z.sum() * 0, 0)
        total = values.sum()
        positive, negative = labels.bool(), ~labels.bool()
        if positive.any() and negative.any():
            mean = (values[positive].mean() + values[negative].mean()) * 0.5
        else:
            mean = values.mean()
        return LossComponent(mean, total, count)

    cell_relation = balanced(values[:cell_count], targets[:cell_count])
    consistency = balanced(values[cell_count:], targets[cell_count:])
    relation_count = cell_count + consistency_count
    relation_sum = cell_relation.sum + consistency.sum
    relation_mean = ((cell_relation.mean if cell_relation.mean is not None else cell_relation.sum)
                     + consistency_weight * (consistency.mean if consistency.mean is not None else consistency.sum)) if relation_count else None
    relation = LossComponent(relation_mean, relation_sum, relation_count)
    metric = LossComponent(None, z.sum() * 0, 0)
    components = (content_loss, pass1_loss, pass2_loss, local_loss, relation, metric)
    factors = (weights.content, weights.pass1_surface, weights.pass2_surface, weights.local_surface,
               weights.relation, weights.metric)
    total = sum((part.mean if part.mean is not None else part.sum) * factor
                for part, factor in zip(components, factors))
    return DirectPrototypeLoss(total, *components, cell_relation, consistency, refs, cell_targets,
                               cell_valid, consistency_targets, consistency_valid)
