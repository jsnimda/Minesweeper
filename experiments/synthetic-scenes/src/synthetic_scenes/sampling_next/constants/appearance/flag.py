# Flag designs, style-specific bases and transformations.

INDEPENDENT_FLAG_PROBABILITY = 0.50

FLAG_DESIGN_WEIGHTS = {
    "classic": 25,
    "triangular": 35,
    "rectangular": 15,
    "swallowtail": 15,
    "waving": 10,
}

FLAG_BASE_WEIGHTS = {
    "trapezium": 50,
    "stepped": 50,
}

MODERN_FLAG_BASE_WEIGHTS = {
    "none": 50,
    "rounded": 50,
}

FLAG_FLIP_PROBABILITY = 0.50

FLAG_ROTATION_PROBABILITY = 0.50

FLAG_ROTATION_RANGE = (-20.00, 20.00)

FLAG_SCALE_RANGE = (0.75, 1.25)

FLAG_DISTORTION_PROBABILITY = 0.50

FLAG_SX_RANGE = (0.80, 1.20)

FLAG_SY_RANGE = (0.80, 1.20)

FLAG_DISPLACEMENT_PROBABILITY = 0.50

FLAG_DX_RANGE = (-0.08, 0.08)

FLAG_DY_RANGE = (-0.08, 0.08)
