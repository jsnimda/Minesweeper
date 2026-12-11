"""Axis-aligned geometry; boxes use half-open xyxy and float coordinates."""


def transform_box(box, sx=1., sy=1., dx=0., dy=0.):
    left, top, right, bottom = box
    return (left*sx + dx, top*sy + dy, right*sx + dx, bottom*sy + dy)


def transform_numeric_displays(displays, sx=1., sy=1., dx=0., dy=0.):
    """Transform numeric display and character geometry without clipping it."""
    result = {}
    for name, display in displays.items():
        characters = []
        for character in display["characters"]:
            ink_box = character["ink_box"]
            characters.append({
                **character,
                "slot_box": transform_box(character["slot_box"], sx, sy, dx, dy),
                "ink_box": None if ink_box is None else transform_box(ink_box, sx, sy, dx, dy),
            })
        result[name] = {
            **display,
            "box": transform_box(display["box"], sx, sy, dx, dy),
            "characters": characters,
        }
    return result


def transform_board(metadata, sx=1., sy=1., dx=0., dy=0.):
    """Transform annotations without mutating the input.

    Unchanged nested metadata, including style parameters, may be shared.
    """
    result = dict(metadata)
    result['boxes'] = {
        name: transform_box(box, sx, sy, dx, dy)
        for name, box in metadata['boxes'].items()
    }
    if "numeric_displays" in metadata:
        result["numeric_displays"] = transform_numeric_displays(
            metadata["numeric_displays"], sx, sy, dx, dy,
        )
    if 'cell_boxes' in metadata:
        result['cell_boxes'] = [
            [transform_box(box, sx, sy, dx, dy) for box in row]
            for row in metadata['cell_boxes']
        ]
    if 'x_edges' in metadata:
        result['x_edges'] = [x*sx + dx for x in metadata['x_edges']]
    if 'y_edges' in metadata:
        result['y_edges'] = [y*sy + dy for y in metadata['y_edges']]
    if 'x_edges' in metadata and 'y_edges' in metadata:
        result['grid_origin'] = (result['x_edges'][0], result['y_edges'][0])
    elif 'grid_origin' in metadata:
        x, y = metadata['grid_origin']
        result['grid_origin'] = (x*sx + dx, y*sy + dy)
    result['coordinate_space'] = 'image'
    if 'window_box' in metadata:
        result['window_box'] = transform_box(metadata['window_box'], sx, sy, dx, dy)
    return result


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
