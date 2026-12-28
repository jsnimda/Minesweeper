
import random
from collections import deque
from enum import IntEnum

import numpy as np

from ..sampling.policies.gameplay import GameplayOptions


def generate_minefield(
    rows: int,
    columns: int,
    mine_count: int,
    rng: random.Random,
    *, target_number: int | None = None,
    target_position: tuple[int, int] | None = None,
) -> np.ndarray:
    if rows <= 0 or columns <= 0:
        raise ValueError("Board dimensions must be positive")

    if not 0 <= mine_count < rows * columns:
        raise ValueError("Invalid mine count")

    board = np.zeros((rows, columns), dtype=np.int8)

    if target_number is None:
        positions = rng.sample(range(rows * columns), mine_count)
    else:
        if target_position is None or not 1 <= target_number <= 8:
            raise ValueError("Target number requires a position and value 1..8")
        r, c = target_position
        if not (0 <= r < rows and 0 <= c < columns):
            raise ValueError("Target position outside board")
        neighbors = [rr * columns + cc
                     for rr in range(max(0, r-1), min(rows, r+2))
                     for cc in range(max(0, c-1), min(columns, c+2))
                     if (rr, cc) != (r, c)]
        excluded = set(neighbors) | {r * columns + c}
        available = [i for i in range(rows * columns) if i not in excluded]
        if not (target_number <= len(neighbors) and
                0 <= mine_count - target_number <= len(available)):
            raise ValueError("Target incompatible with mine count or dimensions")
        positions = (rng.sample(neighbors, target_number) +
                     rng.sample(available, mine_count - target_number))

    board.flat[positions] = -1

    counts = _neighbor_counts(board == -1)
    board[board != -1] = counts[board != -1]
    return board


def _neighbors(row, column, rows, columns):
    for r in range(max(0, row - 1), min(rows, row + 2)):
        for c in range(max(0, column - 1), min(columns, column + 2)):
            if (r, c) != (row, column):
                yield r, c


def reveal_region(
    board: np.ndarray,
    start_row: int,
    start_column: int,
) -> np.ndarray:
    rows, columns = board.shape

    if not (0 <= start_row < rows and 0 <= start_column < columns):
        raise ValueError("Reveal coordinates outside board")

    if board[start_row, start_column] == -1:
        raise ValueError("Cannot reveal a mine")

    revealed = np.zeros(board.shape, dtype=bool)
    _reveal(board, revealed, (start_row, start_column))
    return revealed


def _reveal(board, revealed, start):
    """Flood into the existing mask and return only newly revealed positions."""
    queue = deque([start])
    added = []
    while queue:
        pos = queue.popleft()
        if revealed[pos]:
            continue
        revealed[pos] = True
        added.append(pos)
        if board[pos] == 0:
            for neighbor in _neighbors(*pos, *board.shape):
                if not revealed[neighbor] and board[neighbor] != -1:
                    queue.append(neighbor)
    return added


class _Pool:
    """Indexed swap removal keeps random selection and transfers constant-time."""

    def __init__(self, positions):
        self.items = positions
        self.indices = {pos: i for i, pos in enumerate(positions)}

    def take(self, rng):
        pos = rng.choice(self.items)
        self.remove(pos)
        return pos

    def remove(self, pos):
        index = self.indices.pop(pos)
        last = self.items.pop()
        if index < len(self.items):
            self.items[index] = last
            self.indices[last] = index

    def add(self, pos):
        self.indices[pos] = len(self.items)
        self.items.append(pos)


class _Candidates:
    def __init__(self, eligible, frontier):
        self.near = _Pool(list(zip(*np.nonzero(eligible & frontier))))
        self.remote = _Pool(list(zip(*np.nonzero(eligible & ~frontier))))

    def take(self, rng, remote_probability):
        pool = self.remote if rng.random() < remote_probability else self.near
        if not pool.items:
            pool = self.near if pool is self.remote else self.remote
        return pool.take(rng)

    def update(self, board, added):
        # The click was removed by take; only flood-fill additions remain.
        for pos in added[1:]:
            pool = self.remote if pos in self.remote.indices else self.near
            pool.remove(pos)
        for pos in added:
            if board[pos] > 0:
                for neighbor in _neighbors(*pos, *board.shape):
                    if neighbor in self.remote.indices:
                        self.remote.remove(neighbor)
                        self.near.add(neighbor)


def _frontier(board, revealed):
    return ~revealed & (_neighbor_counts(revealed & (board > 0)) > 0)


def simulate_progress(
    board: np.ndarray,
    progress: float,
    rng: random.Random,
    initial: np.ndarray | None = None,
    remote_click_probability: float = GameplayOptions.remote_click_probability,
) -> np.ndarray:
    if not 0.0 <= progress <= 1.0:
        raise ValueError("Progress must be between 0 and 1")
    revealed = np.zeros(board.shape, dtype=bool)
    if initial is not None:
        revealed |= initial
    safe = board != -1
    target = max(1, round(int(safe.sum()) * progress))
    count = int(revealed.sum())
    if count >= target:
        return revealed
    candidates = _Candidates(safe & ~revealed, _frontier(board, revealed))
    while count < target:
        click = candidates.take(rng, remote_click_probability) if count else candidates.remote.take(rng)
        added = _reveal(board, revealed, click)
        count += len(added)
        if count < target:
            candidates.update(board, added)
    return revealed


def _conversion_count(rng, count, probability, bounds):
    return round(count * rng.uniform(*bounds)) if rng.random() < probability else 0


def _mark(board, revealed, triggered, progress, rng, options):
    flags = np.zeros_like(revealed)
    questions = np.zeros_like(revealed)
    if rng.random() < options.no_flag_probability:
        return flags, questions
    mines = board == -1
    if triggered is not None:
        mines[triggered] = False
    maximum = round(int(mines.sum()) * progress)
    low, high = options.flag_rate_range
    count = rng.randint(round(maximum * low), round(maximum * high))
    if not count:
        return flags, questions
    frontier = _frontier(board, revealed)
    candidates = _Candidates(mines, frontier)
    intended = [candidates.take(rng, options.remote_flag_probability) for _ in range(count)]
    wrong = _conversion_count(rng, count, options.wrong_flag_probability, options.wrong_flag_ratio_range)
    marks = _conversion_count(rng, count, options.question_mark_probability, options.question_mark_ratio_range)
    safe = (board != -1) & ~revealed
    wrong = min(wrong, int(safe.sum()))
    marks = min(marks, count - wrong)
    converted = rng.sample(intended, wrong + marks)
    for pos in intended:
        flags[pos] = True
    for pos in converted:
        flags[pos] = False
    for pos in converted[wrong:]:
        questions[pos] = True
    if wrong:
        candidates = _Candidates(safe, frontier)
        for _ in range(wrong):
            flags[candidates.take(rng, options.remote_flag_probability)] = True
    return flags, questions


def generate_game(
    rows: int = 9,
    columns: int = 9,
    mine_count: int = 10,
    status: str = "new",
    progress: float = 0.0,
    seed: int = 42,
    elapsed_seconds: int = 0,
    *, mode: str = "normal",
    target_number: int | None = None,
    gameplay_options: GameplayOptions | dict | None = None,
    question_mark_count: int = 0,
    question_mark_limit: int = 0,
) -> dict:
    """Generate logical gameplay, with optional explicit question-mark overrides.

    New games may carry one safe starting marker. Sampled question marks replace
    intended flags on mines, so loss reveals those mines. Explicit count and limit
    requests instead select covered unflagged cells, excluding mines on loss.
    """
    if status not in {"new", "active", "won", "lost"}:
        raise ValueError(f"Unsupported status: {status}")

    for name, value in (("question_mark_count", question_mark_count), ("question_mark_limit", question_mark_limit)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if question_mark_count and question_mark_limit:
        raise ValueError("question_mark_count and question_mark_limit are mutually exclusive")
    if (question_mark_count or question_mark_limit) and status not in {"active", "lost"}:
        raise ValueError("Question marks require an active or lost game")

    if not 0.0 <= progress <= 1.0:
        raise ValueError("Progress must be between 0 and 1")

    if status == "active" and progress <= 0.0:
        raise ValueError("Active games require positive progress")

    if status == "active" and progress >= 1.0:
        raise ValueError("Active games must have progress below 1")

    if status == "lost" and mine_count == 0:
        raise ValueError("Cannot lose a game without mines")

    if isinstance(elapsed_seconds, (bool, np.bool_)) or not isinstance(
        elapsed_seconds, (int, np.integer)
    ):
        raise ValueError("Elapsed seconds must be an integer")

    if elapsed_seconds < 0:
        raise ValueError("Elapsed seconds cannot be negative")

    if status == "new" and elapsed_seconds != 0:
        raise ValueError("New games must have zero elapsed seconds")

    if gameplay_options is None:
        options = GameplayOptions()
    elif isinstance(gameplay_options, dict):
        try:
            options = GameplayOptions(**gameplay_options)
        except TypeError as exc:
            raise ValueError("Invalid gameplay options") from exc
    elif isinstance(gameplay_options, GameplayOptions):
        options = gameplay_options
    else:
        raise ValueError("Invalid gameplay options")

    rng = random.Random(seed)

    if rows <= 0 or columns <= 0 or not 0 <= mine_count < rows * columns:
        raise ValueError("Invalid board dimensions or mine count")
    if mode not in {"normal", "targeted"}:
        raise ValueError("Unknown generation mode")
    target = None
    if mode == "targeted":
        if status == "new" or target_number is None or not 1 <= target_number <= 8:
            raise ValueError("Targeted mode requires a visible number 1..8")
        candidates = []
        for r in range(rows):
            for c in range(columns):
                n = (min(rows, r+2)-max(0, r-1)) * (min(columns, c+2)-max(0, c-1)) - 1
                if target_number <= n and 0 <= mine_count-target_number <= rows*columns-n-1:
                    candidates.append((r, c))
        if not candidates or (status == "lost" and rows*columns-mine_count == 1):
            raise ValueError("No feasible target position for this game")
        target = rng.choice(candidates)
    elif target_number is not None:
        raise ValueError("Use targeted mode for target_number")

    board = generate_minefield(
        rows=rows,
        columns=columns,
        mine_count=mine_count,
        rng=rng,
        target_number=target_number,
        target_position=target,
    )

    revealed = np.zeros(board.shape, dtype=bool)
    flags = np.zeros(board.shape, dtype=bool)
    triggered_mine = None
    questions = np.zeros_like(revealed)
    starting_markers = np.zeros_like(revealed)
    if status == "new" and rng.random() < options.starting_marker_probability:
        safe = np.flatnonzero(board != -1)
        starting_markers.flat[rng.choice(safe)] = True


    if status in {"active", "lost"}:
        revealed = simulate_progress(
            board,
            progress,
            rng,
            remote_click_probability=options.remote_click_probability,
            initial=reveal_region(board, *target) if target is not None else None,
        )

        if np.all(revealed | (board == -1)):
            status = "won"

    if status == "won":
        revealed = board != -1
        flags = board == -1
    elif status in {"active", "lost"}:
        if status == "lost":
            triggered_mine = tuple(map(int, rng.choice(np.argwhere(board == -1))))
        flags, questions = _mark(board, revealed, triggered_mine, progress, rng, options)

    game = {
        "generation_mode": mode,
        "target_number": target_number,
        "target_position": target,
        "seed": seed,
        "board": board,
        "revealed": revealed,
        "flags": flags,
        "starting_markers": starting_markers,
        "status": status,
        "triggered_mine": triggered_mine,
        "elapsed_seconds": int(elapsed_seconds),
    }
    if questions.any() and not (question_mark_count or question_mark_limit):
        game["question_marks"] = questions
    if (question_mark_count or question_mark_limit) and status != "won":
        eligible = ~revealed & ~flags
        if status == "lost":
            eligible &= board != -1
        positions = np.argwhere(eligible)
        if question_mark_count > len(positions):
            raise ValueError("Not enough covered, unflagged cells for question_mark_count")
        count = int(question_mark_count or min(question_mark_limit, len(positions)))
        indices = rng.sample(range(len(positions)), count)
        markers = np.zeros(board.shape, dtype=bool)
        rows_marked, columns_marked = positions[indices].T
        markers[rows_marked, columns_marked] = True
        game["question_marks"] = markers
    return game


class CellState(IntEnum):
    REVEALED_EMPTY = 0
    ONE = 1
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    HIDDEN = 9
    FLAG = 10
    MINE = 11
    EXPLODED_MINE = 12
    WRONG_FLAG = 13
    QUESTION_MARK = 14
    FLAG_ON_MINE = 15  # Rendered appearance only; never returned by get_visible_cells.


def get_visible_cells(game: dict) -> np.ndarray:
    """Derive displayed states, with lost-game mine reveals overriding markers.

    The optional question_marks mask is for active or lost games and cannot
    overlap revealed cells or flags. A marker on an underlying mine stays
    covered during play but is replaced by the mine appearance on loss.
    """
    board = game["board"]
    cells = np.full(board.shape, CellState.HIDDEN, dtype=np.int8)
    cells[game["revealed"]] = board[game["revealed"]]
    if "question_marks" in game:
        markers = np.asarray(game["question_marks"])
        if markers.dtype != np.bool_ or markers.shape != board.shape:
            raise ValueError("question_marks must be a boolean mask matching the board shape")
        if markers.any() and game["status"] not in {"active", "lost"}:
            raise ValueError("Question marks require an active or lost game")
        if np.any(markers & (game["revealed"] | game["flags"])):
            raise ValueError("Question marks cannot overlap revealed cells or flags")
        cells[markers] = CellState.QUESTION_MARK
    if game["status"] == "lost":
        cells[board == -1] = CellState.MINE
    cells[game["flags"]] = CellState.FLAG
    if game["status"] == "lost":
        cells[game["flags"] & (board != -1)] = CellState.WRONG_FLAG
        if game["triggered_mine"] is not None:
            cells[game["triggered_mine"]] = CellState.EXPLODED_MINE
    if "starting_markers" in game:
        markers = np.asarray(game["starting_markers"])
        if (markers.dtype != np.bool_ or markers.shape != board.shape
                or np.any(markers & (cells != CellState.HIDDEN))):
            raise ValueError("starting_markers must mark hidden cells only")
    return cells


def _neighbor_counts(mask: np.ndarray) -> np.ndarray:
    """Count true neighboring cells without wrapping at board edges."""
    rows, columns = mask.shape
    padded = np.pad(mask.astype(np.int8), 1)
    counts = np.zeros(mask.shape, dtype=np.int8)
    for dr in range(3):
        for dc in range(3):
            if (dr, dc) != (1, 1):
                counts += padded[dr:dr + rows, dc:dc + columns]
    return counts
