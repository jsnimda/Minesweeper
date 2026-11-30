FLAG_DESIGN_WEIGHTS = {
    "classic": 0.25,
    "triangular": 0.25,
    "rectangular": 0.15,
    "swallowtail": 0.15,
    "waving": 0.10,
    "outline": 0.10,
}

# Only the Classic design uses a base.
FLAG_BASE_WEIGHTS = {
    "trapezium": 0.50,
    "stepped": 0.50,
}

FLAG_FLIP_PROBABILITY = 0.50
FLAG_ROTATION_PROBABILITY = 0.50
FLAG_ROTATION_RANGE = (-20.0, 20.0)
FLAG_STROKE_WIDTH_RANGE = (0.035, 0.075)
FLAG_SCALE_RANGE = (0.50, 0.85)
FLAG_DISTORTION_PROBABILITY = 0.50
FLAG_SX_RANGE = (0.80, 1.20)
FLAG_SY_RANGE = (0.80, 1.20)
FLAG_DISPLACEMENT_PROBABILITY = 0.50
FLAG_DX_RANGE = (-0.08, 0.08)
FLAG_DY_RANGE = (-0.08, 0.08)
