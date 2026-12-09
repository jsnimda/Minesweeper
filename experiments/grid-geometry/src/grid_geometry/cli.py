"""Command-line access to geometry generation, training and evaluation."""

import argparse
import json
import os

from .config import MODEL_NAMES, generation_preset, training_options
from .paths import DATASETS_DIR, EVALUATIONS_DIR, PROJECT_ROOT, RUNS_DIR, _directory_name


def nonnegative(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a nonnegative integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def positive(value):
    number = nonnegative(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def directory_name(value):
    try:
        _directory_name(value, "artifact")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def model_parameters(value):
    try:
        result = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a JSON object") from exc
    if not isinstance(result, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return result


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate geometry datasets, train models and evaluate saved runs.",
        epilog="Examples: grid-geometry generate --preset smoke; grid-geometry train --model PhaseGridUNetAxial; grid-geometry evaluate --checkpoint best",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate a synthetic geometry dataset")
    generate.add_argument("--preset", choices=("smoke", "development", "evaluation_only"), default="smoke")
    generate.add_argument("--dataset-name", type=directory_name, help="Destination name (default: preset)")
    for split in ("train", "val", "test"):
        generate.add_argument(f"--{split}", type=nonnegative, help=f"Override {split} split count")
    generate.add_argument("--seed", type=nonnegative, help="Override preset seed")
    generate.add_argument("--workers", type=positive, default=os.process_cpu_count() or 1)
    generate.add_argument("--png-compression", type=nonnegative, choices=range(10), default=1, metavar="0-9")

    train = commands.add_parser("train", help="Train a fresh geometry model")
    train.add_argument("--preset", choices=("smoke", "development"), default="smoke")
    train.add_argument("--model", choices=tuple(MODEL_NAMES), default="PhaseGridUNetDilated")
    train.add_argument("--model-parameters", type=model_parameters, default=None, help="JSON object of architecture parameters")
    train.add_argument("--dataset-name", type=directory_name, help="Dataset name (default: preset)")
    train.add_argument("--run-name", type=directory_name, help="Run name (default: preset and short model name)")
    train.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    for option in ("epochs", "batch-size", "patience", "cosine-t-max"):
        train.add_argument(f"--{option}", type=positive)
    train.add_argument("--workers", type=nonnegative, default=0)
    train.add_argument("--optimizer", choices=("adam", "adamw"), default="adamw")
    train.add_argument("--seed", type=nonnegative, default=42)
    train.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    evaluate = commands.add_parser("evaluate", help="Evaluate a saved geometry run")
    evaluate.add_argument("--preset", choices=("smoke", "development"), default="smoke")
    evaluate.add_argument("--run-name", type=directory_name, help="Run name (default: preset_dilated)")
    evaluate.add_argument("--dataset-name", type=directory_name, help="Dataset name (default: preset)")
    evaluate.add_argument("--checkpoint", choices=("best", "last"), default="best")
    evaluate.add_argument("--evaluation-name", type=directory_name, help="Destination name (default: run_checkpoint_on_dataset)")
    evaluate.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    evaluate.add_argument("--limit", type=positive, help="Maximum samples per evaluated split")
    evaluate.add_argument("--seed", type=nonnegative, default=42)
    return parser


def require_new_destination(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Destination already exists: {path}")


def run_generate(args):
    destination = DATASETS_DIR / (args.dataset_name or args.preset)
    require_new_destination(destination)
    from .dataset.generator import generate_dataset
    from .dataset.sampling_config import GenerationConfig

    options = generation_preset(args.preset)
    for key in ("train", "val", "test", "seed"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    config = GenerationConfig(**options, workers=args.workers, png_compression=args.png_compression)
    print(f"Generating {args.preset}: {options}; workers={args.workers}; PNG compression={args.png_compression}", flush=True)
    generate_dataset(destination, config)
    print(f"Generated dataset: {destination}")


def run_train(args):
    dataset_name = args.dataset_name or args.preset
    run_name = args.run_name or f"{args.preset}_{MODEL_NAMES[args.model]}"
    destination = RUNS_DIR / run_name
    require_new_destination(destination)
    from .training.runs import prepare_and_train, training_config

    options = training_options(args.preset)
    for key in ("epochs", "batch_size", "patience", "cosine_t_max"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if args.epochs is not None and args.cosine_t_max is None:
        options["cosine_t_max"] = args.epochs
    options.update(
        architecture=args.model,
        architecture_parameters=args.model_parameters or {},
        device=args.device,
        workers=args.workers,
        optimizer=args.optimizer,
        seed=args.seed,
        amp=args.amp,
    )
    config = training_config(PROJECT_ROOT, dataset_name, run_name, options)
    print(f"Training {args.preset}: dataset={dataset_name}; settings={options}", flush=True)
    prepare_and_train(config)
    print(f"Training artifacts: {destination}")


def run_evaluate(args):
    run_name = args.run_name or f"{args.preset}_dilated"
    dataset_name = args.dataset_name or args.preset
    evaluation_name = args.evaluation_name or f"{run_name}_{args.checkpoint}_on_{dataset_name}"
    _directory_name(evaluation_name, "evaluation")
    destination = EVALUATIONS_DIR / evaluation_name
    require_new_destination(destination)
    from .evaluation.runs import evaluate_run, load_evaluation_run

    run = load_evaluation_run(RUNS_DIR, run_name, DATASETS_DIR / dataset_name, args.checkpoint)
    splits = tuple(split for split in ("val", "test") if run.dataset_config[split] > 0)
    print(f"Evaluating splits: {', '.join(splits)}; device={args.device}; limit per split={args.limit}; seed={args.seed}", flush=True)
    evaluate_run(
        run,
        device=args.device,
        limit=args.limit,
        seed=args.seed,
        evaluation_root=destination,
        checkpoint_path=run.checkpoint_path,
        splits=splits,
        fresh=True,
    )
    print(f"Evaluation artifacts: {destination}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        {"generate": run_generate, "train": run_train, "evaluate": run_evaluate}[args.command](args)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
