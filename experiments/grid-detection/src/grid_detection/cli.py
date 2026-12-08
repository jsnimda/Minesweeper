"""Command-line access to the detector's generation and training workflows."""
import argparse
import os

from grid_detection.config import MODEL_NAME, generation_preset, training_options
from grid_detection.names import validate_directory_name
from grid_detection.research import DATA_DIR, PROJECT_ROOT, RUNS_DIR


def nonnegative(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return value


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def directory_name(value):
    try:
        validate_directory_name(value, "artifact")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def build_parser():
    parser = argparse.ArgumentParser(description="Generate detection datasets and train detector models.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate a synthetic detection dataset")
    generate.add_argument("--preset", choices=("smoke", "development", "evaluation_only"), default="smoke")
    generate.add_argument("--dataset-name", type=directory_name, help="Destination name (default: preset)")
    for split in ("train", "val", "test"):
        generate.add_argument(f"--{split}", type=nonnegative, help=f"Override {split} split count")
    generate.add_argument("--seed", type=nonnegative, help="Override preset seed")
    generate.add_argument("--workers", type=positive, default=os.process_cpu_count() or 1, help="Generation processes (default: available CPUs)")
    generate.add_argument("--png-encoder", choices=("pillow", "fpng"), default="fpng")
    generate.add_argument("--png-compression", type=nonnegative, choices=range(10), default=1, metavar="0-9")

    train = commands.add_parser("train", help="Train a detector on a generated dataset")
    train.add_argument("--preset", choices=("smoke", "development"), default="smoke")
    train.add_argument("--dataset-name", type=directory_name, help="Dataset name (default: preset)")
    train.add_argument("--run-name", type=directory_name, help="Run name (default: preset)")
    train.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N (default: auto)")
    for option in ("epochs", "imgsz", "batch"):
        train.add_argument(f"--{option}", type=positive, help=f"Override preset {option}")
    train.add_argument("--workers", type=nonnegative, default=4)
    train.add_argument("--patience", type=nonnegative, default=20)
    train.add_argument("--optimizer", default="auto")
    train.add_argument("--seed", type=nonnegative, default=42)
    return parser


def require_new_destination(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Destination already exists: {path}")


def run_generate(args):
    from grid_detection.config import default_sampling
    from grid_detection.dataset.generator import generate_dataset

    options = generation_preset(args.preset)
    for key in ("train", "val", "test", "seed"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    destination = DATA_DIR / (args.dataset_name or args.preset)
    require_new_destination(destination)
    print(f"Generating {args.preset}: {options}; workers={args.workers}; PNG={args.png_encoder}, compression={args.png_compression}", flush=True)
    generate_dataset(destination, **options, workers=args.workers, png_encoder=args.png_encoder,
                     png_compression=args.png_compression, scene_details=True, sampling=default_sampling())
    print(f"Generated dataset: {destination}")


def run_train(args):
    from grid_detection.training import prepare_training_options, resolve_device, train_model

    dataset_name = args.dataset_name or args.preset
    run_name = args.run_name or args.preset
    destination = RUNS_DIR / run_name
    require_new_destination(destination)
    options = training_options(args.preset)
    for key in ("epochs", "imgsz", "batch", "workers", "patience", "optimizer", "seed"):
        value = getattr(args, key)
        if value is not None:
            options[key] = value
    device = resolve_device(args.device)
    options = prepare_training_options(options, device)
    print(f"Training {args.preset}: dataset={dataset_name}; model={MODEL_NAME}; epochs={options['epochs']}; imgsz={options['imgsz']}; batch={options['batch']}; device={device}; AMP={options['amp']}", flush=True)
    train_model(dataset_name=dataset_name, run_name=run_name, preset=args.preset,
                requested_device=args.device, device=device, model_path=PROJECT_ROOT / "weights" / MODEL_NAME,
                training=options, data_dir=DATA_DIR, runs_dir=RUNS_DIR, project_root=PROJECT_ROOT)
    print(f"Training artifacts: {destination}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        (run_generate if args.command == "generate" else run_train)(args)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
