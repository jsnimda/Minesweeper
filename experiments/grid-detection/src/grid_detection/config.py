"""Independent CLI presets and default configurations."""


def generation_preset(name):
    presets = {
        "smoke": {
            "train": 80,
            "val": 20,
            "test": 20,
            "seed": 42,
        },
        "development": {
            "train": 2000,
            "val": 500,
            "test": 500,
            "seed": 43,
        },
        "evaluation_only": {
            "train": 0,
            "val": 0,
            "test": 1000,
            "seed": 44,
        },
    }
    return presets[name]


def training_options(name):
    presets = {
        "smoke": {
            "epochs": 2,
            "imgsz": 640,
            "batch": 4,
        },
        "development": {
            "epochs": 100,
            "imgsz": 1280,
            "batch": 8,
        },
    }
    return dict(
        patience=20,
        workers=4,
        optimizer="auto",
        seed=42,
        deterministic=True,
        pretrained=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.05,
        scale=0.1,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        bgr=0.0,
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        plots=True,
        val=True,
        save=True,
        **presets[name],
    )


def default_sampling():
    from grid_detection.dataset.sampling_config import DetectionSamplingConfig
    from synthetic_scenes.sampling.policy import SamplingPolicy

    return DetectionSamplingConfig(policy=SamplingPolicy())


MODEL_NAME = "yolo26s.pt"
