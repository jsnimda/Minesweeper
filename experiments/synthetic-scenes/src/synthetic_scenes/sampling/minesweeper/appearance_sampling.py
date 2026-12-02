"""Production GameAppearance sampling, independent of scene construction."""
from copy import deepcopy
import math

from synthetic_scenes.assets.fonts import google as google_fonts
from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
from synthetic_scenes.provenance import asset_inventory
from synthetic_scenes.sampling import choose, validate_weights
from synthetic_scenes.schema import GameAppearance
from . import flag_sampling as flag, font_sampling as font, mine_sampling as mine
from . import surface_sampling as surface
from .background_sampling import BACKGROUND_BRIGHTNESS_WEIGHTS, BACKGROUND_MODE_WEIGHTS, sample_region_background
from synthetic_scenes.minesweeper.colors import mix_rgb
from .color_sampling import COLOR_MODE_WEIGHTS, COLOR_THEME_WEIGHTS, sample_surface_palette
from .color_perturbation import DEFAULT_PERTURBATION_POLICY, resolve_perturbation_policy
from .digit_color_sampling import CONVENTIONAL_DIGIT_SOURCE_WEIGHTS, DIGIT_COLOR_MODE_WEIGHTS, sample_digit_palette
from .flag_color_sampling import FLAG_COLOR_MODE_WEIGHTS, OUTLINE_FLAG_COLOR_MODE_WEIGHTS, flagged_surface_color, sample_flag_colors
from synthetic_scenes.minesweeper.fonts import local_font_path, local_typeface_for, require_builtin_font
from .game_state_color_sampling import (EXPLODED_COLOR_MODE_WEIGHTS, QUESTION_MARK_COLOR_MODE_WEIGHTS,
    WRONG_FLAG_CROSS_COLOR_MODE_WEIGHTS, sample_exploded_fill, sample_question_mark_color, sample_wrong_flag_cross)
from .mine_color_sampling import MINE_COLOR_MODE_WEIGHTS, sample_mine_color
from .padding_sampling import PADDING_MODE_WEIGHTS, PADDING_SCALE_RANGE, sample_region_padding_scale
from synthetic_scenes.minesweeper.palette import BoardPalette
from synthetic_scenes.minesweeper.styles import THEMES
from synthetic_scenes.minesweeper.styles import classic, flat, google, microsoft, rounded, windows7
from synthetic_scenes.minesweeper.styles.microsoft import resolve_palette as microsoft_palette

SPLIT_POOLS = {"train": "training", "val": "validation", "test": "test"}

# The customization gate is configurable. On the customized branch each
# symbol independently keeps its built-in design half the time by default.
DEFAULT_POLICY = {
    "custom_probability": 1.0,
    "default_theme_probability": .65,
    "independent_flag_probability": .5,
    "independent_mine_probability": .5,
    "colors_enabled": True,
    "board_color_mode_weights": COLOR_MODE_WEIGHTS,
    "board_color_theme_weights": COLOR_THEME_WEIGHTS,
    "digit_color_mode_weights": DIGIT_COLOR_MODE_WEIGHTS,
    "conventional_digit_source_weights": CONVENTIONAL_DIGIT_SOURCE_WEIGHTS,
    "flag_color_mode_weights": FLAG_COLOR_MODE_WEIGHTS,
    "outline_flag_color_mode_weights": OUTLINE_FLAG_COLOR_MODE_WEIGHTS,
    "mine_color_mode_weights": MINE_COLOR_MODE_WEIGHTS,
    "question_mark_color_mode_weights": QUESTION_MARK_COLOR_MODE_WEIGHTS,
    "exploded_color_mode_weights": EXPLODED_COLOR_MODE_WEIGHTS,
    "wrong_flag_cross_color_mode_weights": WRONG_FLAG_CROSS_COLOR_MODE_WEIGHTS,
    "color_perturbation": DEFAULT_PERTURBATION_POLICY,
    "region_background_enabled": True,
    "region_padding_enabled": True,
    "region_background_mode_weights": BACKGROUND_MODE_WEIGHTS,
    "region_background_brightness_weights": BACKGROUND_BRIGHTNESS_WEIGHTS,
    "region_padding_mode_weights": PADDING_MODE_WEIGHTS,
    "region_padding_scale_range": PADDING_SCALE_RANGE,
    "overrides": {},
    "board_style_weights": surface.BOARD_STYLE_WEIGHTS,
    "classic_bevel_variation_probability": surface.CLASSIC_BEVEL_VARIATION_PROBABILITY,
    "classic_bevel_ratio_range": surface.CLASSIC_BEVEL_RATIO_RANGE,
    "classic_border_variation_probability": surface.CLASSIC_BORDER_VARIATION_PROBABILITY,
    "classic_border_ratio_range": surface.CLASSIC_BORDER_RATIO_RANGE,
    "classic_revealed_border_weights": surface.CLASSIC_REVEALED_BORDER_WEIGHTS,
    "windows7_covered_shadow_probability": surface.WINDOWS7_COVERED_SHADOW_PROBABILITY,
    "windows7_lighting_style_weights": surface.WINDOWS7_LIGHTING_STYLE_WEIGHTS,
    "microsoft_gap_variation_probability": surface.MICROSOFT_GAP_VARIATION_PROBABILITY,
    "microsoft_gap_ratio_range": surface.MICROSOFT_GAP_RATIO_RANGE,
    "microsoft_elevation_probability": surface.MICROSOFT_ELEVATION_PROBABILITY,
    "microsoft_elevation_variation_probability": surface.MICROSOFT_ELEVATION_VARIATION_PROBABILITY,
    "microsoft_elevation_ratio_range": surface.MICROSOFT_ELEVATION_RATIO_RANGE,
    "google_boundary_mode_weights": surface.GOOGLE_BOUNDARY_MODE_WEIGHTS,
    "google_boundary_variation_probability": surface.GOOGLE_BOUNDARY_VARIATION_PROBABILITY,
    "google_boundary_ratio_range": surface.GOOGLE_BOUNDARY_RATIO_RANGE,
    "flat_border_variation_probability": surface.FLAT_BORDER_VARIATION_PROBABILITY,
    "flat_border_ratio_range": surface.FLAT_BORDER_RATIO_RANGE,
    "rounded_gap_variation_probability": surface.ROUNDED_GAP_VARIATION_PROBABILITY,
    "rounded_gap_ratio_range": surface.ROUNDED_GAP_RATIO_RANGE,
    "rounded_radius_variation_probability": surface.ROUNDED_RADIUS_VARIATION_PROBABILITY,
    "rounded_radius_ratio_range": surface.ROUNDED_RADIUS_RATIO_RANGE,
    "flag_design_weights": flag.FLAG_DESIGN_WEIGHTS,
    "flag_base_weights": flag.FLAG_BASE_WEIGHTS,
    "flag_flip_probability": flag.FLAG_FLIP_PROBABILITY,
    "flag_rotation_probability": flag.FLAG_ROTATION_PROBABILITY,
    "flag_rotation_range": flag.FLAG_ROTATION_RANGE,
    "flag_stroke_width_range": flag.FLAG_STROKE_WIDTH_RANGE,
    "flag_scale_range": flag.FLAG_SCALE_RANGE,
    "flag_distortion_probability": flag.FLAG_DISTORTION_PROBABILITY,
    "flag_sx_range": flag.FLAG_SX_RANGE,
    "flag_sy_range": flag.FLAG_SY_RANGE,
    "flag_displacement_probability": flag.FLAG_DISPLACEMENT_PROBABILITY,
    "flag_dx_range": flag.FLAG_DX_RANGE,
    "flag_dy_range": flag.FLAG_DY_RANGE,
    "font_category_weights": font.FONT_CATEGORY_WEIGHTS,
    "font_pool_weights": font.FONT_POOL_WEIGHTS,
    "font_bold_probability": font.FONT_BOLD_PROBABILITY,
    "font_scale_range": font.FONT_SCALE_RANGE,
    "font_distortion_probability": font.FONT_DISTORTION_PROBABILITY,
    "font_sx_range": font.FONT_SX_RANGE,
    "font_sy_range": font.FONT_SY_RANGE,
    "font_displacement_probability": font.FONT_DISPLACEMENT_PROBABILITY,
    "font_dx_range": font.FONT_DX_RANGE,
    "font_dy_range": font.FONT_DY_RANGE,
    "mine_design_weights": mine.MINE_DESIGN_WEIGHTS,
    "windows7_mine_variant_weights": mine.WINDOWS7_MINE_VARIANT_WEIGHTS,
    "mine_flip_probability": mine.MINE_FLIP_PROBABILITY,
    "mine_rotation_probability": mine.MINE_ROTATION_PROBABILITY,
    "mine_rotation_range": mine.MINE_ROTATION_RANGE,
    "mine_stroke_width_range": mine.MINE_STROKE_WIDTH_RANGE,
    "mine_scale_range": mine.MINE_SCALE_RANGE,
    "mine_distortion_probability": mine.MINE_DISTORTION_PROBABILITY,
    "mine_sx_range": mine.MINE_SX_RANGE,
    "mine_sy_range": mine.MINE_SY_RANGE,
    "mine_displacement_probability": mine.MINE_DISPLACEMENT_PROBABILITY,
    "mine_dx_range": mine.MINE_DX_RANGE,
    "mine_dy_range": mine.MINE_DY_RANGE,
}


def resolve_appearance_policy(overrides=None):
    """Replace named settings. A weight mapping replaces that entire distribution."""
    supplied = {} if overrides is None else overrides
    if not isinstance(supplied, dict) or supplied.keys() - DEFAULT_POLICY.keys():
        raise ValueError("Unknown appearance policy setting")
    policy = deepcopy(DEFAULT_POLICY | supplied)
    pools = supplied.get('font_pool_weights', {})
    if not isinstance(pools, dict) or pools.keys() - font.FONT_POOL_WEIGHTS.keys():
        raise ValueError('Invalid font pool splits')
    policy['font_pool_weights'] = deepcopy(font.FONT_POOL_WEIGHTS | pools)
    policy['color_perturbation'] = resolve_perturbation_policy(supplied.get('color_perturbation'))
    brightness = supplied.get('region_background_brightness_weights', {})
    if not isinstance(brightness, dict) or brightness.keys() - BACKGROUND_BRIGHTNESS_WEIGHTS.keys():
        raise ValueError('Invalid background brightness styles')
    policy['region_background_brightness_weights'] = deepcopy(BACKGROUND_BRIGHTNESS_WEIGHTS | brightness)
    for key, value in policy.items():
        if key.endswith("_probability"):
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ValueError(f"Invalid probability: {key}")
        elif key == 'font_pool_weights':
            for split, weights in value.items():
                allowed = set(font.FONT_POOL_WEIGHTS[split])
                validate_weights(weights, allowed, f'{split} font pool')
                value[split] = {name: weights[name] for name in font.FONT_POOL_WEIGHTS[split] if name in weights}
        elif key == 'region_background_brightness_weights':
            for style, weights in value.items():
                allowed = set(BACKGROUND_BRIGHTNESS_WEIGHTS[style])
                validate_weights(weights, allowed, f'{style} background brightness')
                value[style] = {name: weights[name] for name in BACKGROUND_BRIGHTNESS_WEIGHTS[style] if name in weights}
        elif key.endswith("_weights"):
            defaults = DEFAULT_POLICY[key]
            validate_weights(value, set(defaults), key)
            # Preserve catalog order when reading a sorted JSON snapshot.
            policy[key] = {name: value[name] for name in defaults if name in value}
        elif key.endswith("_range"):
            try:
                finite = all(type(v) in (float, int) and math.isfinite(v) for v in value)
            except (TypeError, OverflowError):
                finite = False
            if (not isinstance(value, (list, tuple)) or len(value) != 2
                    or not finite
                    or value[0] > value[1]):
                raise ValueError(f"Invalid range: {key}")
            field = key.removesuffix("_range")
            if field == "google_boundary_ratio":
                field = "boundary_ratio"
            for endpoint in value:
                GameAppearance.model_validate({field: endpoint})
                if field in ("font_sx", "font_sy") and endpoint <= 0:
                    raise ValueError(f"Invalid scale: {key}")
        elif key.endswith("_enabled") and type(value) is not bool:
            raise ValueError(f"Expected boolean: {key}")
    concrete = policy["overrides"]
    if not isinstance(concrete, dict) or concrete.keys() & {"style", "cell_size", "zoom"}:
        raise ValueError("Select style with board_style_weights and set size and zoom in the task")
    if isinstance(concrete.get('palette_override'), BoardPalette):
        concrete['palette_override'] = concrete['palette_override'].model_dump(exclude_none=True)
    if 'mine_variant' in concrete:
        GameAppearance.model_validate({'style': 'windows7', 'mine_variant': concrete['mine_variant']})
    for style, fields in surface.SURFACE_FIELDS_BY_STYLE.items():
        for key in fields & concrete.keys():
            GameAppearance.model_validate({'style': style, key: concrete[key]})
    for key in ('font_sx', 'font_sy', 'font_dx', 'font_dy'):
        if key in concrete:
            value = concrete[key]
            try:
                valid = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                valid = False
            if not valid or (key in ('font_sx', 'font_sy') and value <= 0):
                raise ValueError(f'Invalid font override: {key}')
    for style, weight in policy["board_style_weights"].items():
        if weight:
            applicable = {key: value for key, value in concrete.items()
                          if key not in surface.SURFACE_FIELDS or key in surface.SURFACE_FIELDS_BY_STYLE[style]}
            GameAppearance.model_validate({"style": style, **applicable})
    if policy['custom_probability'] and 'font_family' not in concrete:
        for split in SPLIT_POOLS:
            for category, weight in policy['font_category_weights'].items():
                if weight and not _available_families(split, category, policy):
                    raise ValueError(f'No enabled {category} fonts for {split}')
    return policy


def _available_families(split, category, policy):
    pools = policy['font_pool_weights'][SPLIT_POOLS[split]]
    return {pool: weight for pool, weight in pools.items()
            if weight > 0 and category in FONT_FAMILIES[pool] and FONT_FAMILIES[pool][category]}


def _allowed_families(split, policy):
    pools = policy['font_pool_weights'][SPLIT_POOLS[split]]
    return {family for pool, weight in pools.items() if weight > 0
            for names in FONT_FAMILIES[pool].values() for family in names}


def _family_weights(family):
    weights = tuple(bold for bold in (False, True) if local_typeface_for(family, bold) is not None)
    if not weights:
        raise ValueError(f"No supported regular or bold face for {family}")
    return weights


def prepare_fonts(policy, splits):
    """Prepare selectable faces in the parent, downloading Google Fonts if needed."""
    families = {}
    concrete = policy["overrides"]
    forced = concrete.get("font_family")
    builtin = None
    for split in splits:
        if forced and forced not in _allowed_families(split, policy):
            raise ValueError(f"Font {forced!r} is outside the prepared {split} pool")
        if forced:
            names = [forced]
        elif policy["custom_probability"]:
            names = [family for category, weight in policy["font_category_weights"].items() if weight
                     for pool in _available_families(split, category, policy)
                     for family in FONT_FAMILIES[pool][category]]
        else:
            names = []
        for name in names:
            if name not in families:
                if not families:
                    google_fonts.download()
                families[name] = _family_weights(name)
            if "bold" in concrete and concrete["bold"] not in families[name]:
                raise ValueError(f"Requested weight is unavailable for {name}")
            if forced and policy['custom_probability'] < 1 and concrete.get('bold', True) not in families[name]:
                raise ValueError(f"Built-in branch weight is unavailable for {name}")
        if policy['custom_probability'] < 1 and not forced:
            bold = concrete.get('bold', True)
            require_builtin_font(bold)
            builtin = {'family': 'Arial', 'bold': bold, 'resolution': 'verified system face'}
        elif policy['custom_probability'] < 1:
            builtin = {'family': forced, 'bold': concrete.get('bold', True),
                       'resolution': 'prepared local face'}
    files = {family: sorted(path for path in local_font_path(family).rglob("*")
                            if path.suffix.lower() in (".ttf", ".otf") and "italic" not in path.name.lower())
             for family in families}
    return {"resolution": "prepared upright faces at supported 400/700 weights; built-in verified when used",
            "split_pools": deepcopy(policy['font_pool_weights']), "supported_bold": families,
            "builtin_font": builtin,
            "inventory": asset_inventory(files) if files else {"status": "not_applicable"}}


def _transforms(rng, policy, prefix):
    values = {}
    for gate, axes in (("distortion", ("sx", "sy")), ("displacement", ("dx", "dy"))):
        if rng.random() < policy[f"{prefix}_{gate}_probability"]:
            for axis in axes:
                key = f"{prefix}_{axis}"
                values[key] = rng.uniform(*policy[key + "_range"])
    return values


def _font(rng, policy, split, faces):
    overrides = policy["overrides"]
    family = overrides.get("font_family")
    if family is None:
        category = choose(rng, policy["font_category_weights"])
        pool = choose(rng, _available_families(split, category, policy))
        family = rng.choice(tuple(FONT_FAMILIES[pool][category]))
    weights = faces[family] if faces is not None else _family_weights(family)
    if not weights or any(type(weight) is not bool for weight in weights):
        raise ValueError(f'Invalid supported weights for {family}')
    bold = weights[0] if len(weights) == 1 else rng.random() < policy["font_bold_probability"]
    bold = overrides.get('bold', bold)
    if bold not in weights:
        raise ValueError(f'Requested weight is unavailable for {family}')
    return {"font_family": family, "bold": bold, "font_scale": rng.uniform(*policy["font_scale_range"]),
            **_transforms(rng, policy, "font")}


def _symbol(rng, policy, prefix):
    design_key = prefix + "_design"
    if design_key in policy["overrides"]:
        design = policy["overrides"][design_key]
    elif rng.random() < policy[f"independent_{prefix}_probability"]:
        design = choose(rng, policy[design_key + "_weights"])
    else:
        design = None
    if design is None:
        return {}
    values = {design_key: design, **_transforms(rng, policy, prefix)}
    fields = ("scale", "stroke_width") if prefix == 'flag' or design in mine.STROKED_MINE_DESIGNS else ("scale",)
    for field in fields:
        key = f"{prefix}_{field}"
        values[key] = rng.uniform(*policy[key + "_range"])
    values[prefix + "_flip"] = rng.random() < policy[prefix + "_flip_probability"]
    if rng.random() < policy[prefix + "_rotation_probability"]:
        values[prefix + "_rotation"] = rng.uniform(*policy[prefix + "_rotation_range"])
    if prefix == "flag" and design == "classic":
        values["flag_base"] = choose(rng, policy["flag_base_weights"])
    return values


def _surface(rng, policy, style):
    values = {}
    ratios = {"classic": ("bevel", "border"), "windows7": (), "microsoft": ("gap",),
              "google": ("boundary",), "flat": ("border",), "rounded": ("gap", "radius")}[style]
    if style == "classic":
        values["classic_border_orientation"] = choose(rng, policy["classic_revealed_border_weights"])
    if style == "microsoft":
        sampled_elevation = rng.random() < policy["microsoft_elevation_probability"]
        values["microsoft_elevation"] = policy["overrides"].get("microsoft_elevation", sampled_elevation)
        if values["microsoft_elevation"]:
            ratios += ("elevation",)
    if style == "google":
        values["google_boundary_mode"] = choose(rng, policy["google_boundary_mode_weights"])
    if style == "windows7":
        shadow = rng.random() < policy["windows7_covered_shadow_probability"]
        lighting = choose(rng, policy["windows7_lighting_style_weights"])
        variants = policy['windows7_mine_variant_weights']
        if len(variants) == 2 and len(set(variants.values())) == 1:
            variant = rng.choice(tuple(variants))
        else:
            variant = choose(rng, variants)
        values.update(windows7_covered_shadow=shadow, windows7_lighting_style=lighting, mine_variant=variant)
    for ratio in ratios:
        key = f"{style}_{ratio}"
        if rng.random() < policy[key + "_variation_probability"]:
            field = "boundary_ratio" if key == "google_boundary" else key + "_ratio"
            values[field] = rng.uniform(*policy[key + "_ratio_range"])
    return values


def _builtin_revealed(style, theme):
    """Return a representative revealed face from the renderer's existing theme."""
    if style == 'classic':
        return classic.THEMES[theme][0]
    if style == 'windows7':
        colors = windows7.THEMES[theme]
        return mix_rgb(colors['opened_dark'], colors['opened_light'], .5)
    if style == 'microsoft':
        return microsoft.REVEALED_DEFAULT[0]
    if style == 'google':
        return google.THEMES[theme][1][0]
    if style == 'flat':
        return flat.THEMES[theme][1]
    return rounded.THEMES[theme][1]


def _builtin_covered(style, theme):
    """Return a representative covered face from the renderer's existing theme."""
    if style == 'classic':
        return classic.THEMES[theme][0]
    if style == 'windows7':
        colors = windows7.THEMES[theme]
        return mix_rgb(colors['dark'], colors['light'], .5)
    if style == 'microsoft':
        return microsoft.THEMES[theme][0]
    if style == 'google':
        return google.THEMES[theme][0][0]
    if style == 'flat':
        return flat.THEMES[theme][0]
    return rounded.THEMES[theme][0]


def _colors(rng, appearance, overrides, policy):
    if "palette_override" in overrides:
        palette = overrides["palette_override"]
        palette = BoardPalette.model_validate(palette) if palette is not None else None
    else:
        palette = sample_surface_palette(rng, mode_weights=policy['board_color_mode_weights'],
            theme_weights=policy['board_color_theme_weights'], perturbation=policy['color_perturbation'])
    style = appearance["style"]
    result = {}
    custom_surfaces = palette is not None and palette.has_surfaces
    covered = palette.covered if custom_surfaces else _builtin_covered(style, appearance['theme'])
    revealed = palette.revealed if custom_surfaces else _builtin_revealed(style, appearance['theme'])
    surfaces = microsoft_palette(palette) if custom_surfaces and style == 'microsoft' else None
    flagged = flagged_surface_color(style, covered, resolved_palette=surfaces)
    fixed = palette.model_dump(exclude_none=True) if palette is not None else {}
    design = overrides.get('flag_design', appearance.get('flag_design'))
    flag_roles = ('flag_ink',) if design == 'outline' else ('flag_fill', 'flag_ink')
    roles = {}
    if any(name not in fixed for name in flag_roles):
        roles.update(sample_flag_colors(flagged, rng, design=design,
            mode_weights=policy['flag_color_mode_weights'],
            outline_mode_weights=policy['outline_flag_color_mode_weights'],
            perturbation=policy['color_perturbation']))
    mine_body = fixed.get('mine_body')
    if mine_body is None:
        mine_body = sample_mine_color(revealed, rng, mode_weights=policy['mine_color_mode_weights'],
                                      perturbation=policy['color_perturbation'])
    roles['mine_body'] = mine_body
    if 'exploded_fill' not in fixed:
        roles['exploded_fill'] = sample_exploded_fill(mine_body, rng,
            mode_weights=policy['exploded_color_mode_weights'], perturbation=policy['color_perturbation'])
    if 'wrong_flag_cross' not in fixed:
        roles['wrong_flag_cross'] = sample_wrong_flag_cross(rng,
            mode_weights=policy['wrong_flag_cross_color_mode_weights'], perturbation=policy['color_perturbation'])
    if 'question_mark' not in fixed:
        roles['question_mark'] = sample_question_mark_color(covered, rng,
            mode_weights=policy['question_mark_color_mode_weights'], perturbation=policy['color_perturbation'])
    result['palette_override'] = {**roles, **fixed}
    if 'digit_palette' not in overrides:
        result['digit_palette'] = sample_digit_palette(revealed, rng, style=style,
            mode_weights=policy['digit_color_mode_weights'], source_weights=policy['conventional_digit_source_weights'],
            perturbation=policy['color_perturbation'])
    return result


def sample_appearance(rng, policy, *, split, cell_size, zoom=1., faces=None):
    """Sample a validated request from a resolved policy, without drawing a raster."""
    if split not in SPLIT_POOLS:
        raise ValueError(f"Unknown dataset split: {split}")
    style = choose(rng, policy["board_style_weights"])
    themes = THEMES[style]
    theme = themes[0] if len(themes) == 1 or rng.random() < policy["default_theme_probability"] else rng.choice(themes[1:])
    overrides = policy["overrides"]
    result = {"style": style, "theme": overrides.get("theme", theme), "cell_size": cell_size, "zoom": zoom}
    if "font_family" in overrides:
        family = overrides["font_family"]
        if family not in _allowed_families(split, policy):
            raise ValueError(f"Font {family!r} is outside the prepared {split} pool")
    if rng.random() < policy["custom_probability"]:
        result.update(_surface(rng, policy, style), **_font(rng, policy, split, faces))
        for prefix in ("flag", "mine"):
            result.update(_symbol(rng, policy, prefix))
        if policy["colors_enabled"]:
            result.update(_colors(rng, result, overrides, policy))
        if policy["region_background_enabled"]:
            result["region_background"] = sample_region_background(style, rng,
                mode_weights=policy['region_background_mode_weights'],
                brightness_weights=policy['region_background_brightness_weights'][style],
                perturbation=policy['color_perturbation'])
        if policy["region_padding_enabled"]:
            result["region_padding_scale"] = sample_region_padding_scale(style, rng,
                mode_weights=policy['region_padding_mode_weights'], scale_range=policy['region_padding_scale_range'])
    else:
        family = overrides.get('font_family')
        bold = overrides.get('bold', True)
        if family is None:
            require_builtin_font(bold)
        else:
            weights = faces[family] if faces is not None else _family_weights(family)
            if bold not in weights:
                raise ValueError(f'Requested weight is unavailable for {family}')
    flag_design = overrides.get('flag_design', result.get('flag_design'))
    mine_design = overrides.get('mine_design', result.get('mine_design'))
    result.update(deepcopy({key: value for key, value in overrides.items()
                            if (key not in surface.SURFACE_FIELDS or key in surface.SURFACE_FIELDS_BY_STYLE[style])
                            and (not key.startswith('flag_') or key == 'flag_design'
                                 or flag_design is not None or style == 'windows7')
                            and (not key.startswith('mine_') or key in ('mine_design', 'mine_variant')
                                 or mine_design is not None)
                            and (key != 'flag_base' or flag_design == 'classic'
                                 or (flag_design is None and style == 'windows7'))
                            and (key != 'mine_stroke_width' or mine_design in mine.STROKED_MINE_DESIGNS)
                            and (key != "palette_override" or key not in result)}))
    GameAppearance.model_validate(result)
    return result
