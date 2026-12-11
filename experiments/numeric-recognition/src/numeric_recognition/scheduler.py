"""Learning rate schedule indexed by successful optimizer updates."""

import math

from .config import TrainingConfig


class UpdateScheduler:
    """Set the rate before each update; persist the number of completed updates.

    Warmup uses ceil(fraction * total), capped to leave at least one cosine
    update. The first cosine update uses the peak; the last uses the floor
    when there are at least two cosine updates. A one-step run uses the peak.
    """

    def __init__(self, optimizer, config: TrainingConfig, total_updates: int):
        if type(total_updates) is not int or total_updates < 1:
            raise ValueError('total_updates must be positive')
        self.optimizer = optimizer
        self.total_updates = total_updates
        self.mode = config.scheduler
        self.peak = config.learning_rate
        self.minimum = config.min_learning_rate
        self.start_factor = config.warmup_start_factor
        self.warmup_updates = min(total_updates - 1, math.ceil(config.warmup_fraction * total_updates))
        self.completed_updates = 0
        self._apply()

    def rate(self, index: int) -> float:
        if not 0 <= index < self.total_updates:
            raise ValueError('Update index outside schedule')
        if self.mode == 'none':
            return self.peak
        if index < self.warmup_updates:
            t = index / self.warmup_updates
            return self.peak * (self.start_factor + (1 - self.start_factor) * t)
        remaining = self.total_updates - self.warmup_updates
        t = (index - self.warmup_updates) / max(1, remaining - 1)
        return self.minimum + (self.peak - self.minimum) * (1 + math.cos(math.pi * t)) / 2

    def _apply(self):
        rate = self.rate(min(self.completed_updates, self.total_updates - 1))
        for group in self.optimizer.param_groups:
            group['lr'] = rate

    def step(self):
        if self.completed_updates >= self.total_updates:
            raise ValueError('Schedule exhausted')
        self.completed_updates += 1
        self._apply()

    def state_dict(self) -> dict:
        return {name: getattr(self, name) for name in ('total_updates', 'mode', 'peak', 'minimum',
                'start_factor', 'warmup_updates', 'completed_updates')}

    def load_state_dict(self, state: dict):
        expected = self.state_dict()
        if not isinstance(state, dict) or state.keys() != expected.keys() or any(
                state[k] != expected[k] for k in expected if k != 'completed_updates'):
            raise ValueError('Scheduler settings differ from checkpoint')
        count = state['completed_updates']
        if type(count) is not int or not 0 <= count <= self.total_updates:
            raise ValueError('Invalid completed update count')
        self.completed_updates = count
        self._apply()
