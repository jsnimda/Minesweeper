"""Independent desktop component sampling and composition."""
import colorsys
from datetime import date, timedelta

from synthetic_scenes.sampling.policies.desktop import DesktopPolicy
from synthetic_scenes.sampling.utils import choose


def sample_resolution(rng, *, policy: DesktopPolicy):
    category = choose(rng, policy.resolution_category_weights)
    width, height = rng.choice(policy.resolution_options[category])
    scale = float(choose(rng, policy.display_scale_weights_by_category[category]))
    return {"screen": {"width": width, "height": height, "scale": scale}, "resolution_category": category}


def sample_shell(rng, *, policy: DesktopPolicy):
    shell = choose(rng, policy.shell_weights)
    style = choose(rng, policy.taskbar_style_weights) if shell == "taskbar" else "modern"
    scheme = choose(rng, policy.color_scheme_weights_by_style[style])
    return {"shell": shell, "style": style, "color_scheme": scheme}


def sample_accent(rng, *, style, policy: DesktopPolicy):
    if not choose(rng, policy.custom_accent_weights_by_style[style]):
        return None
    hue = rng.random()
    saturation = rng.uniform(*policy.accent_saturation_range)
    lightness = rng.uniform(*policy.accent_lightness_range)
    rgb = colorsys.hls_to_rgb(hue, lightness, saturation)
    return "#{:02X}{:02X}{:02X}".format(*(round(value * 255) for value in rgb))


def sample_clock(rng, *, policy: DesktopPolicy):
    day = date(2020, 1, 1) + timedelta(days=rng.randrange(365 * 7))
    return {"clock_date": day.strftime("%m/%d/%Y"), "clock_time": f"{rng.randrange(24):02d}:{rng.randrange(60):02d}"}


def sample_visibility(rng, *, shell, policy: DesktopPolicy):
    relevant = {"taskbar": ("show_taskbar",), "dock": ("show_dock", "show_status_bar"), "top_panel": ("show_top_panel",)}
    if shell not in relevant:
        raise ValueError("Unknown desktop shell")
    fields = {name: rng.random() < policy.component_visibility_probabilities[name] for name in relevant[shell]}
    category = None
    if shell == "dock" and fields["show_dock"]:
        category = choose(rng, policy.dock_height_weights)
        fields["dock_height"] = rng.randint(*policy.dock_height_ranges[category])
    return {"desktop": fields, "dock_height_category": category}


def sample_wallpaper(rng, *, policy: DesktopPolicy):
    category = choose(rng, policy.wallpaper_type_weights)
    wallpaper = {"category": category, "seed": rng.getrandbits(64)}
    if category != "procedural":
        wallpaper["placement"] = choose(rng, policy.wallpaper_placement_weights)
    return wallpaper


def sample_applications(rng, *, policy: DesktopPolicy):
    cleanliness = choose(rng, policy.cleanliness_weights)
    count = choose(rng, policy.extra_window_count_weights_by_cleanliness[cleanliness])
    windows = [{"type": choose(rng, policy.application_type_weights), "seed": rng.getrandbits(64)} for _ in range(count)]
    return {"cleanliness": cleanliness, "windows": windows}


def sample_desktop(rng, *, policy: DesktopPolicy):
    resolution = sample_resolution(rng, policy=policy)
    desktop = sample_shell(rng, policy=policy)
    desktop["accent_color"] = sample_accent(rng, style=desktop["style"], policy=policy)
    desktop.update(sample_clock(rng, policy=policy))
    visibility = sample_visibility(rng, shell=desktop["shell"], policy=policy)
    desktop.update(visibility["desktop"])
    wallpaper = sample_wallpaper(rng, policy=policy)
    apps = sample_applications(rng, policy=policy)
    return {"screen": resolution["screen"], "desktop": desktop, "wallpaper": wallpaper,
            "windows": apps["windows"], "cleanliness": apps["cleanliness"],
            "metadata": {"resolution_category": resolution["resolution_category"],
                         "dock_height_category": visibility["dock_height_category"],
                         "application_count": len(apps["windows"])}}
