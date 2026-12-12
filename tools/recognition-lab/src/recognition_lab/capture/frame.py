"""A screenshot and its optional desktop coordinate mapping."""
from dataclasses import dataclass

from PIL import Image

from ..recognition.results import DesktopMapping


@dataclass
class Frame:
    image: Image.Image
    mapping: DesktopMapping | None
    diagnostics: str
