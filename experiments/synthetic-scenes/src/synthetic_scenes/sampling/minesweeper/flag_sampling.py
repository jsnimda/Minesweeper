FLAG_DESIGN_WEIGHTS = {
    "classic": 0.25,
    "triangular": 0.35,
    "rectangular": 0.15,
    "swallowtail": 0.15,
    "waving": 0.10,
}

# Classic and modern designs have disjoint base inventories.
FLAG_BASE_WEIGHTS = {
    "trapezium": 0.50,
    "stepped": 0.50,
}

MODERN_FLAG_BASE_WEIGHTS = {"none": 0.50, "rounded": 0.50}

FLAG_FLIP_PROBABILITY = 0.50
FLAG_ROTATION_PROBABILITY = 0.50
FLAG_ROTATION_RANGE = (-20.0, 20.0)
FLAG_SCALE_RANGE = (0.75, 1.25)
FLAG_DISTORTION_PROBABILITY = 0.50
FLAG_SX_RANGE = (0.80, 1.20)
FLAG_SY_RANGE = (0.80, 1.20)
FLAG_DISPLACEMENT_PROBABILITY = 0.50
FLAG_DX_RANGE = (-0.08, 0.08)
FLAG_DY_RANGE = (-0.08, 0.08)
