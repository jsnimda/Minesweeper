"""Public input models and lightweight output types for the active renderer.

The renderer validates dictionaries but continues to use their original values:
model defaults describe omitted options without inserting them into requests.
"""
from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, ValidationInfo, field_validator, model_validator

from .minesweeper import defaults
from .minesweeper.geometry import validate_cross, validate_region_padding_scale, validate_zoom
from .minesweeper.palette import BoardPalette, RGB
from .minesweeper.font_defaults import resolve_font_defaults
from .minesweeper.validation import validate_digit_palette, validate_style, validate_symbol_compatibility


Seed = StrictInt | StrictFloat | StrictStr | bytes | bytearray | None
SceneMode = Literal['desktop', 'game', 'grid']
GameStyle = Literal['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded']
ApplicationType = Literal[
    'browser', 'file_manager', 'spreadsheet', 'document_editor', 'presentation',
    'code_editor', 'terminal', 'calculator', 'settings', 'sudoku', 'other_puzzle',
    'media_viewer',
]


class SceneModel(BaseModel):
    model_config = ConfigDict(extra='forbid', arbitrary_types_allowed=True)


class ScreenSpec(SceneModel):
    # Screenshot dimensions are physical pixels.
    width: Annotated[StrictInt, Field(ge=320)]
    height: Annotated[StrictInt, Field(ge=240)]
    scale: StrictFloat = 1.0

    @field_validator('scale', mode='before')
    @classmethod
    def check_scale(cls, value):
        return validate_zoom(value)


def validate_desktop_style(desktop):
    if desktop["style"] == "classic" and desktop["shell"] != "taskbar":
        raise ValueError("Classic desktop style requires the taskbar shell")


class DesktopSpec(SceneModel):
    shell: Literal['taskbar', 'dock', 'top_panel']
    style: Literal['modern', 'classic']
    color_scheme: Literal['default', 'light', 'dark']
    accent_color: StrictStr | None = None
    clock_time: StrictStr = '12:34'
    clock_date: StrictStr = '11/21/2026'
    show_taskbar: StrictBool = True
    show_dock: StrictBool = True
    show_status_bar: StrictBool = True
    show_top_panel: StrictBool = True
    dock_height: Annotated[StrictInt, Field(ge=32, le=120)] = 74

    @model_validator(mode="after")
    def check_shell_style(self):
        validate_desktop_style({"shell": self.shell, "style": self.style})
        return self

    @field_validator('accent_color')
    @classmethod
    def check_accent_color(cls, value):
        if value:
            digits = value.lstrip('#')
            try:
                if len(digits) < 6:
                    raise ValueError
                int(digits[:6], 16)
            except ValueError:
                raise ValueError('accent_color must start with six hexadecimal digits') from None
        return value


class WallpaperSpec(SceneModel):
    category: StrictStr
    seed: Seed
    subtype: Literal['solid', 'linear', 'radial', 'multi_gradient', ''] | None = None
    placement: Literal['cover', 'fit', 'repeat'] = 'cover'
    background_color: StrictStr | tuple[int, int, int] | tuple[int, int, int, int] | StrictInt | None = '#202020'
    tile_size: tuple[Annotated[StrictInt, Field(gt=0)], Annotated[StrictInt, Field(gt=0)]] | None = None

    @field_validator('category')
    @classmethod
    def check_category(cls, value: str, info: ValidationInfo) -> str:
        assets = (info.context or {}).get('wallpaper_assets')
        categories = {'artwork', 'photographs'} if assets is None else set(assets)
        if value != 'procedural' and value not in categories:
            raise ValueError(f'Unknown wallpaper category: {value}')
        return value


class GameAppearance(SceneModel):
    style: GameStyle = defaults.STYLE
    region_background: RGB | None = None
    region_padding_scale: StrictFloat | None = None
    numeric_appearance: dict | None = None

    @field_validator("region_padding_scale", mode="before")
    @classmethod
    def check_region_padding_scale(cls, value):
        return None if value is None else validate_region_padding_scale(value)

    theme: StrictStr = defaults.THEME
    cell_size: Annotated[StrictInt, Field(ge=8)] = defaults.CELL_SIZE
    zoom: StrictFloat = defaults.ZOOM

    @field_validator('zoom', mode='before')
    @classmethod
    def check_zoom(cls, value):
        return validate_zoom(value)

    minimum_glyph_height: Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)] | None = None
    min_flag_size: tuple[Annotated[StrictInt, Field(gt=0)], Annotated[StrictInt, Field(gt=0)]] | None = None
    min_mine_size: tuple[Annotated[StrictInt, Field(gt=0)], Annotated[StrictInt, Field(gt=0)]] | None = None
    legibility_capture_scale: tuple[Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)],
                                   Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)]] | None = None
    legibility_pitch_scale: tuple[Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)],
                                   Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)]] | None = None
    font_family: StrictStr | None = None
    font_scale: Annotated[StrictFloat, Field(ge=.3, le=.9)] | None = None
    bold: StrictBool | None = None
    font_sx: StrictFloat = defaults.FONT_SX
    font_sy: StrictFloat = defaults.FONT_SY
    font_dx: StrictFloat = defaults.FONT_DX
    font_dy: StrictFloat = defaults.FONT_DY
    digit_palette: tuple[StrictStr, StrictStr, StrictStr, StrictStr, StrictStr, StrictStr, StrictStr, StrictStr] | None = None
    palette_override: BoardPalette | None = None
    # The renderer ignores boundary_ratio for non-Google styles.
    boundary_ratio: Annotated[StrictFloat, Field(ge=0, le=.25)] = defaults.BOUNDARY_RATIO
    google_boundary_mode: Literal['none', 'revealed', 'covered'] = defaults.GOOGLE_BOUNDARY_MODE
    # Classic surface geometry is ignored by other styles.
    classic_bevel_ratio: Annotated[StrictFloat, Field(ge=0, lt=.5, allow_inf_nan=False)] = defaults.CLASSIC_BEVEL_RATIO
    classic_border_ratio: Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)] = defaults.CLASSIC_BORDER_RATIO
    classic_border_orientation: Literal['top_left', 'bottom_right'] = defaults.CLASSIC_BORDER_ORIENTATION
    # Windows 7 surface options are ignored by other styles.
    windows7_covered_shadow: StrictBool = defaults.WINDOWS7_COVERED_SHADOW
    windows7_lighting_style: Literal['banded', 'linear', 'uniform', 'single_band', 'radial'] = defaults.WINDOWS7_LIGHTING_STYLE
    # Microsoft surface options are ignored by other styles.
    microsoft_gap_ratio: Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)] = defaults.MICROSOFT_GAP_RATIO
    microsoft_elevation: StrictBool = defaults.MICROSOFT_ELEVATION
    microsoft_elevation_ratio: Annotated[StrictFloat, Field(ge=0, lt=.5, allow_inf_nan=False)] = defaults.MICROSOFT_ELEVATION_RATIO
    # Flat and Rounded surface options are ignored by other styles.
    flat_border_ratio: Annotated[StrictFloat, Field(gt=0, lt=1, allow_inf_nan=False)] = defaults.FLAT_BORDER_RATIO
    rounded_gap_ratio: Annotated[StrictFloat, Field(gt=0, le=1, allow_inf_nan=False)] = defaults.ROUNDED_GAP_RATIO
    rounded_radius_ratio: Annotated[StrictFloat, Field(gt=0, le=.5, allow_inf_nan=False)] = defaults.ROUNDED_RADIUS_RATIO
    starting_marker_span: StrictFloat = defaults.STARTING_MARKER_SPAN
    starting_marker_thickness: StrictFloat = defaults.STARTING_MARKER_THICKNESS
    starting_marker_cap: Literal["round", "flat", "square"] = "round"
    wrong_flag_span: StrictFloat = defaults.WRONG_FLAG_SPAN
    wrong_flag_thickness: StrictFloat = defaults.WRONG_FLAG_THICKNESS
    wrong_flag_cap: Literal["round", "flat", "square"] = "round"
    min_cross_stroke_width: StrictFloat = 0.0

    mine_variant: Literal['classic', 'flower'] = defaults.MINE_VARIANT

    flag_design: Literal["classic", "triangular", "rectangular", "swallowtail", "waving", "google"] | None = None
    flag_base: Literal["trapezium", "stepped", "none", "rounded"] | None = None
    flag_scale: Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)] = defaults.FLAG_SCALE
    flag_sx: Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)] = defaults.FLAG_SX
    flag_sy: Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)] = defaults.FLAG_SY
    flag_flip: StrictBool = defaults.FLAG_FLIP
    flag_rotation: Annotated[StrictFloat, Field(allow_inf_nan=False)] = defaults.FLAG_ROTATION
    flag_dx: Annotated[StrictFloat, Field(allow_inf_nan=False)] = defaults.FLAG_DX
    flag_dy: Annotated[StrictFloat, Field(allow_inf_nan=False)] = defaults.FLAG_DY

    mine_design: Literal["classic", "circle", "shaded", "flower", "cartoon_bomb", "asterisk"] | None = None
    mine_scale: Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)] = defaults.MINE_SCALE
    mine_sx: Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)] = defaults.MINE_SX
    mine_sy: Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)] = defaults.MINE_SY
    mine_flip: StrictBool = defaults.MINE_FLIP
    mine_rotation: Annotated[StrictFloat, Field(allow_inf_nan=False)] = defaults.MINE_ROTATION
    mine_dx: Annotated[StrictFloat, Field(allow_inf_nan=False)] = defaults.MINE_DX
    mine_dy: Annotated[StrictFloat, Field(allow_inf_nan=False)] = defaults.MINE_DY

    @model_validator(mode="after")
    def check_crosses(self):
        validate_cross(self.starting_marker_span, self.starting_marker_thickness,
                       self.starting_marker_cap, max(1.0, self.min_cross_stroke_width))
        validate_cross(self.wrong_flag_span, self.wrong_flag_thickness,
                       self.wrong_flag_cap, self.min_cross_stroke_width)
        return self


    @model_validator(mode='before')
    @classmethod
    def resolve_font_defaults(cls, value):
        if isinstance(value, dict):
            style = value.get('style', defaults.STYLE)
            if isinstance(style, str) and style in defaults.FONT_DEFAULTS:
                value = dict(value)
                resolved = resolve_font_defaults(
                    style, font_family=value.get('font_family'),
                    bold=value.get('bold'), font_scale=value.get('font_scale'),
                )
                value.update(resolved)
        return value

    @field_validator('digit_palette')
    @classmethod
    def check_digit_palette(cls, value):
        validate_digit_palette(value)
        return value

    @model_validator(mode='after')
    def check_style_options(self):
        validate_style(self.style, self.theme)
        from .minesweeper.numeric_appearance import resolve_numeric_appearance
        try:
            resolve_numeric_appearance(self.numeric_appearance, self.style)
        except TypeError as exc:
            raise ValueError("Invalid numeric appearance fields") from exc
        validate_symbol_compatibility(
            self.style, self.flag_design, self.flag_base, self.mine_design, self.mine_variant,
        )
        return self


class GameContent(SceneModel):
    rows: Annotated[StrictInt, Field(gt=0)]
    columns: Annotated[StrictInt, Field(gt=0)]
    mine_count: Annotated[StrictInt, Field(ge=0)]
    status: Literal['new', 'active', 'won', 'lost']
    progress: Annotated[StrictFloat, Field(ge=0, le=1)]
    seed: Seed
    appearance: GameAppearance
    elapsed_seconds: Annotated[StrictInt, Field(ge=0)] = 0
    generation_mode: Literal['normal', 'targeted'] = 'normal'
    gameplay_options: dict | None = None
    target_number: Annotated[StrictInt, Field(ge=1, le=8)] | None = None
    question_mark_count: Annotated[StrictInt, Field(ge=0)] = 0
    question_mark_limit: Annotated[StrictInt, Field(ge=0)] = 0

    @model_validator(mode='after')
    def check_game(self):
        if self.generation_mode == 'targeted':
            if self.target_number is None or self.status == 'new':
                raise ValueError('targeted generation requires a target number and a non-new status')
        elif self.target_number is not None:
            raise ValueError('target_number requires targeted generation')
        if self.mine_count >= self.rows * self.columns:
            raise ValueError('mine_count must be less than the number of cells')
        if self.status == 'active' and not 0 < self.progress < 1:
            raise ValueError('active games require progress strictly between 0 and 1')
        if self.status == 'lost' and self.mine_count == 0:
            raise ValueError('a lost game requires at least one mine')
        if self.status == 'new' and self.elapsed_seconds != 0:
            raise ValueError('new games must have zero elapsed seconds')
        if self.question_mark_count and self.question_mark_limit:
            raise ValueError('question_mark_count and question_mark_limit are mutually exclusive')
        if self.gameplay_options is not None:
            from .sampling.policies.gameplay import GameplayOptions
            try:
                GameplayOptions(**self.gameplay_options)
            except TypeError as exc:
                raise ValueError("Invalid gameplay options") from exc
        if (self.question_mark_count or self.question_mark_limit) and self.status not in {'active', 'lost'}:
            raise ValueError('question marks require an active or lost game')
        return self


class MinesweeperWindow(SceneModel):
    type: Literal['minesweeper']
    content: GameContent


class ApplicationWindow(SceneModel):
    type: ApplicationType
    seed: Seed


WindowSpec = Annotated[MinesweeperWindow | ApplicationWindow, Field(discriminator='type')]


class SceneSpec(SceneModel):
    mode: SceneMode
    seed: Seed
    windows: list[WindowSpec]
    # Omitted uses the scene seed; explicit None requests a random seed.
    layout_seed: Seed = None
    screen: ScreenSpec | None = None
    desktop: DesktopSpec | None = None
    wallpaper: WallpaperSpec | None = None
    # Dataset sampling records this category in the request for reproducibility.
    cleanliness: StrictStr | None = None

    @model_validator(mode='after')
    def check_mode(self):
        if self.mode == 'desktop':
            if self.screen is None or self.desktop is None or self.wallpaper is None:
                raise ValueError('desktop scenes require screen, desktop, and wallpaper')
        elif len(self.windows) != 1 or not isinstance(self.windows[0], MinesweeperWindow):
            raise ValueError('game and grid scenes require exactly one Minesweeper window')
        return self


Box = tuple[float, float, float, float]


class WindowLayout(TypedDict, total=False):
    index: int
    position: tuple[int, int]
    window_size: tuple[int, int]
    box: Box
    cell_size: int
    content_size: tuple[int, int]


class ResolvedScene(TypedDict, total=False):
    """Requested fields plus optional placement and wallpaper resolution."""
    mode: SceneMode
    seed: Seed
    windows: list[dict]
    screen: dict
    desktop: dict
    wallpaper: dict
    layout_seed: Seed
    cleanliness: str | None
    layout: list[WindowLayout]
    resolved_wallpaper: dict


class BoardAnnotation(TypedDict):
    """Coordinates are in the final image; boxes use half-open xyxy bounds."""
    boxes: dict[str, Box]
    rows: int
    columns: int
    style: GameStyle
    renderer: str
    source: str
    theme: str
    style_parameters: dict
    generation_mode: str
    target_number: int | None
    target_position: tuple[int, int] | None
    board_seed: Seed
    status: str
    board_id: str
    game_state_id: str
    requested_cell_size: NotRequired[int]
    resolved_cell_size: NotRequired[int]
    requested_zoom: NotRequired[float]
    requested_display_scale: NotRequired[float]
    requested_effective_scale: NotRequired[float]
    coordinate_space: NotRequired[str]
    grid_origin: NotRequired[tuple[float, float]]
    numeric_displays: NotRequired[dict]
    numeric_appearance: NotRequired[dict]
    window_box: NotRequired[Box]
    x_edges: NotRequired[list[float]]
    y_edges: NotRequired[list[float]]
    cell_boxes: NotRequired[list[list[Box]]]
    # Rendered appearance IDs; 15 denotes a flag drawn over a visible mine.
    cell_states: NotRequired[list[list[int]]]
    starting_markers: NotRequired[list[list[bool]]]
    starting_marker_positions: NotRequired[list[tuple[int, int]]]
    # Base surface selection, including Windows 7's lost-game opened flags.
    # Microsoft flag overlays do not change the covered surface category.
    opened_surfaces: NotRequired[list[list[bool]]]
    question_mark_count: NotRequired[int]
    question_mark_limit: NotRequired[int]
    mine_positions: NotRequired[list[tuple[int, int]]]


class SceneAnnotations(TypedDict):
    source: Literal['synthetic']
    mode: SceneMode
    seed: Seed
    size: tuple[int, int]
    boards: list[BoardAnnotation]
