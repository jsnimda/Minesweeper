# Grid Detection

Minesweeper grid and interface detection.

Under active development.

## Command-line workflows

Use this component's environment, for example via `uv run`. Generate a smoke
dataset with the notebook's default sampling and capture augmentations:

```sh
uv run grid-detection generate
```

Choose a preset and override individual split counts, seed, and worker count:

```sh
uv run grid-detection generate --preset development --dataset-name custom --train 2000 --val 500 --test 500 --seed 43 --workers 8
```

Train the smoke preset on the smoke dataset:

```sh
uv run grid-detection train
```

For a custom CUDA run:

```sh
uv run grid-detection train --preset development --dataset-name custom --run-name custom-cuda --device cuda:0 --epochs 100 --imgsz 1280 --batch 8
```

Dataset and run destinations must be new. For all options and defaults:

```sh
uv run grid-detection --help
uv run grid-detection generate --help
uv run grid-detection train --help
```

To inspect CLI artifacts, open `notebooks/01_generate_dataset.ipynb` or
`notebooks/02_train.ipynb`, set `DATASET_NAME` or `RUN_NAME` to the artifact
name, and set `GENERATE_DATASET` or `TRAIN_MODEL` to `False` before running the
notebook. The analysis cells load the saved artifacts.
