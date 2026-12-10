"""Independent CLI workflow presets."""

MODEL_NAMES = {
    "PhaseGridUNet": "baseline",
    "PhaseGridUNetAxial": "axial",
    "PhaseGridUNetDilated": "dilated",
    "PhaseGridUNetDirectional": "directional",
    "PhaseGridUNetLattice": "lattice",
    "PhaseGridUNetHybridLite": "hybrid_lite",
}


def generation_preset(name):
    presets = {
        "smoke": {
            "train": 80,
            "val": 20,
            "test": 20,
            "global": 10,
            "seed": 42,
        },
        "development": {
            "train": 4000,
            "val": 500,
            "test": 500,
            "global": 100,
            "seed": 43,
        },
        "evaluation_only": {
            "train": 0,
            "val": 0,
            "test": 1000,
            "global": 200,
            "seed": 44,
        },
    }
    return presets[name]


def training_options(name):
    presets = {
        "smoke": {
            "epochs": 2,
            "cosine_t_max": 2,
            "batch_size": 8,
            "patience": 10,
        },
        "development": {
            "epochs": 100,
            "cosine_t_max": 100,
            "batch_size": 16,
            "patience": 20,
        },
    }
    return {
        "architecture": "PhaseGridUNetDilated",
        "architecture_parameters": {},
        "workers": 0,
        "optimizer": "adamw",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "scheduler": "cosine",
        "cosine_eta_min": 1e-5,
        "seed": 42,
        "device": "auto",
        "amp": True,
        "occupancy_weight": 1.0,
        "boundary_weight": 1.0,
        "selection_metric": "fitness",
        **presets[name],
    }
