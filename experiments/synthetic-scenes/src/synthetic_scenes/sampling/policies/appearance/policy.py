"""Composed appearance sampling policy."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field

from synthetic_scenes.sampling.constants.appearance import style
from synthetic_scenes.sampling.policies.appearance.color import ColorPolicy
from synthetic_scenes.sampling.policies.appearance.font import FontPolicy
from synthetic_scenes.sampling.policies.appearance.flag import FlagPolicy
from synthetic_scenes.sampling.policies.appearance.mine import MinePolicy
from synthetic_scenes.sampling.policies.appearance.padding import PaddingPolicy
from synthetic_scenes.sampling.policies.appearance.style import StylePolicy
from synthetic_scenes.sampling.policies.appearance.surface import SurfacePolicy


@dataclass(frozen=True)
class AppearancePolicy:
    style: StylePolicy = field(default_factory=StylePolicy)
    surface: SurfacePolicy = field(default_factory=SurfacePolicy)
    color: ColorPolicy = field(default_factory=ColorPolicy)
    font: FontPolicy = field(default_factory=FontPolicy)
    flag: FlagPolicy = field(default_factory=FlagPolicy)
    mine: MinePolicy = field(default_factory=MinePolicy)
    padding: PaddingPolicy = field(default_factory=PaddingPolicy)

    @classmethod
    def safe(cls):
        return cls(
            style=StylePolicy(appearance_mode_weights=style.SAFE_APPEARANCE_MODE_WEIGHTS),
            color=ColorPolicy.safe(),
            font=FontPolicy.safe(),
        )

    @classmethod
    def extended(cls):
        return cls(
            style=StylePolicy(appearance_mode_weights=style.EXTENDED_APPEARANCE_MODE_WEIGHTS),
            color=ColorPolicy.extended(),
            font=FontPolicy.extended(),
        )

    def __post_init__(self):
        for name, cls in (("style", StylePolicy), ("surface", SurfacePolicy), ("color", ColorPolicy), ("font", FontPolicy),
                          ("flag", FlagPolicy), ("mine", MinePolicy), ("padding", PaddingPolicy)):
            value = getattr(self, name)
            if isinstance(value, Mapping):
                value = cls(**value)
            elif isinstance(value, cls):
                value = deepcopy(value)
            else:
                raise ValueError(f"Invalid {name} policy")
            object.__setattr__(self, name, value)
