"""Composition and serialization of the sampling domain policies."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields

from synthetic_scenes.sampling.policies.appearance.policy import AppearancePolicy
from synthetic_scenes.sampling.policies.board import BoardPolicy
from synthetic_scenes.sampling.policies.capture import CapturePolicy
from synthetic_scenes.sampling.policies.desktop import DesktopPolicy
from synthetic_scenes.sampling.policies.game_ui import GameUIPolicy
from synthetic_scenes.sampling.policies.gameplay import GameplayPolicy
from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy


@dataclass(frozen=True)
class SamplingPolicy:
    appearance: AppearancePolicy = field(default_factory=AppearancePolicy)
    board: BoardPolicy = field(default_factory=BoardPolicy)
    gameplay: GameplayPolicy = field(default_factory=GameplayPolicy)
    game_ui: GameUIPolicy = field(default_factory=GameUIPolicy)
    desktop: DesktopPolicy = field(default_factory=DesktopPolicy)
    capture: CapturePolicy = field(default_factory=CapturePolicy)
    legibility: LegibilityPolicy = field(default_factory=LegibilityPolicy)

    def __post_init__(self):
        for name, cls in (("appearance", AppearancePolicy), ("board", BoardPolicy),
                          ("gameplay", GameplayPolicy), ("game_ui", GameUIPolicy),
                          ("desktop", DesktopPolicy), ("capture", CapturePolicy),
                          ("legibility", LegibilityPolicy)):
            value = getattr(self, name)
            if isinstance(value, Mapping):
                value = cls(**deepcopy(value))
            elif isinstance(value, cls):
                value = deepcopy(value)
            else:
                raise ValueError(f"Invalid {name} policy")
            object.__setattr__(self, name, value)

        if self.board.target_pitch:
            if self.capture.resize_probability != 0:
                raise ValueError("Target pitch requires disabled ordinary resizing")

    def to_dict(self):
        return {"appearance": asdict(self.appearance), "board": self.board.to_dict(),
                "gameplay": self.gameplay.to_dict(), "game_ui": self.game_ui.to_dict(),
                "desktop": self.desktop.to_dict(), "capture": self.capture.to_dict(),
                "legibility": asdict(self.legibility)}

    @classmethod
    def from_dict(cls, data):
        keys = set(data.get("legibility", {}))
        expected = {item.name for item in fields(LegibilityPolicy)}
        if keys != expected and keys != expected - {"min_flag_size", "min_mine_size"}:
            raise ValueError("Invalid legibility policy")
        return cls(appearance=AppearancePolicy(**deepcopy(data["appearance"])),
                   board=BoardPolicy.from_dict(data["board"]),
                   gameplay=GameplayPolicy.from_dict(data["gameplay"]),
                   game_ui=GameUIPolicy.from_dict(data["game_ui"]),
                   desktop=DesktopPolicy.from_dict(data["desktop"]),
                   capture=CapturePolicy.from_dict(data["capture"]),
                   legibility=LegibilityPolicy(**data["legibility"]))
