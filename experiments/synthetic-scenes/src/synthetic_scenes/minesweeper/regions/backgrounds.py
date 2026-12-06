"""Deterministic colors for explicitly customized game-region backgrounds."""

from ...color.hex import adjust_lightness
from ..drawing import mix


def resolve_background(style: str, primary: str) -> dict[str, str]:
    """Derive Classic bevels by OKLab lightness and other colors by encoded-sRGB mixing."""
    if style == "classic":
        return {
            "surface": primary,
            "header": mix(primary, "#000000", .025),
            "highlight": adjust_lightness(primary, 0.12),
            "shadow": adjust_lightness(primary, -0.12),
        }
    if style == "windows7":
        return {"top": mix(primary, "#ffffff", .35), "middle": primary,
                "bottom": mix(primary, "#000000", .20),
                "lighting": mix(primary, "#000000", .45),
                "frame_outer": mix(primary, "#ffffff", .20),
                "frame_middle": mix(primary, "#000000", .35),
                "frame_inner": mix(primary, "#000000", .65)}
    if style == "microsoft":
        return {"center": mix(primary, "#ffffff", .12),
                "edge": mix(primary, "#000000", .35)}
    if style in ("google", "flat", "rounded"):
        return {"surface": primary}
    raise ValueError(f"Unknown style: {style}")
