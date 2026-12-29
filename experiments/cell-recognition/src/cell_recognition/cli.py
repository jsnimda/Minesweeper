"""Command-line access to the cell recognition experiment workflows."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

from .dataset.constants import PRESETS, SPLITS
from .evaluation_runs import ARCHITECTURES, _name

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"
RUNS_DIR = PROJECT_ROOT / "runs"
EVALUATIONS_DIR = PROJECT_ROOT / "evaluations"
DEFAULT_MODEL = "adaptive_surface_film"
TRAINING_EPOCHS = {"smoke": 2, "development": 100}
TRAINING_PATIENCE = {"smoke": 10, "development": 20}


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def positive(value):
    number = nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def directory_name(value):
    try:
        return _name(value, "artifact name")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser():
    parser = argparse.ArgumentParser(description="Generate, validate, train and evaluate cell recognition experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate a new synthetic board dataset")
    generate.add_argument("--preset", choices=tuple(PRESETS), default="smoke")
    generate.add_argument("--policy", choices=("safe", "extended"), default="extended")
    generate.add_argument("--dataset-name", type=directory_name, help="Destination name (default: preset)")
    for split in SPLITS:
        generate.add_argument(f"--{split}", type=nonnegative)
    generate.add_argument("--seed", type=nonnegative)
    generate.add_argument("--normal-weight", type=float)
    generate.add_argument("--random-weight", type=float)
    generate.add_argument("--workers", type=positive, default=os.process_cpu_count() or 1)
    generate.add_argument("--png-compression", type=nonnegative, choices=range(10), default=1, metavar="0-9")
    generate.add_argument("--max-attempts", type=positive, default=30)
    generate.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)

    atlas = commands.add_parser("generate-content", help="Generate independent Safe training cell atlases")
    atlas.add_argument("--dataset-root", type=Path, required=True, help="Safe board reference")
    atlas.add_argument("--atlas-root", type=Path, required=True)
    from .dataset.constants import TARGET_APPEARANCES

    atlas.add_argument("--weights", nargs=len(TARGET_APPEARANCES), type=nonnegative, metavar="N",
                       help="Integer weights in order " + ", ".join(TARGET_APPEARANCES))
    atlas.add_argument("--augmentation-probability", type=float, default=0.50)
    atlas.add_argument("--max-horizontal", type=float, default=0.05, help="Fraction of captured cell width")
    atlas.add_argument("--max-vertical", type=float, default=0.05, help="Fraction of captured cell height")
    atlas.add_argument("--cells", type=positive, default=4721040)
    atlas.add_argument("--seed", type=nonnegative, default=20261229)
    atlas.add_argument("--workers", type=positive, default=os.process_cpu_count() or 1)
    atlas.add_argument("--width", type=positive, default=512)
    atlas.add_argument("--height", type=positive, default=512)
    atlas.add_argument("--max-attempts", type=positive, default=128)
    atlas.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)

    validate = commands.add_parser("validate", help="Validate and inspect an existing dataset without modifying it")
    validate.add_argument("--preset", choices=tuple(PRESETS), default="smoke")
    validate.add_argument("--dataset-name", type=directory_name)
    validate.add_argument("--level", choices=("metadata", "images", "extraction"), default="images")
    validate.add_argument("--json", action="store_true", help="Print the complete validation and coverage report as JSON")

    train = commands.add_parser("train", help="Train or resume a saved model")
    train.add_argument("--preset", choices=tuple(TRAINING_EPOCHS), default="smoke")
    train.add_argument("--model", choices=tuple(ARCHITECTURES), help=f"Default: {DEFAULT_MODEL}")
    train.add_argument("--dataset-name", type=directory_name)
    train.add_argument("--run-name", type=directory_name)
    train.add_argument("--resume", action="store_true", help="Recover saved settings from last.pt; only epochs, device and workers may change")
    train.add_argument("--device", help="auto, cpu, mps, cuda, or cuda:N (fresh default: auto)")
    train.add_argument("--extraction-method", choices=("hybrid", "fractional"))
    train.add_argument("--context-aggregation", choices=("mean_std", "min_max"))
    for option in ("epochs", "cell-budget", "patience", "cosine-t-max"):
        train.add_argument(f"--{option}", type=positive)
    train.add_argument("--no-early-stopping", action="store_true")
    train.add_argument("--workers", type=nonnegative)
    train.add_argument("--seed", type=nonnegative)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--weight-decay", type=float)
    train.add_argument("--cosine-eta-min", type=float)

    evaluate = commands.add_parser("evaluate", help="Evaluate or reuse a saved checkpoint evaluation")
    evaluate.add_argument("--preset", choices=tuple(TRAINING_EPOCHS), default="smoke")
    evaluate.add_argument("--model", choices=tuple(ARCHITECTURES), help=f"Default run naming uses {DEFAULT_MODEL}; checkpoint determines actual architecture")
    evaluate.add_argument("--dataset-name", type=directory_name)
    evaluate.add_argument("--run-name", type=directory_name)
    evaluate.add_argument("--evaluation-name", type=directory_name)
    evaluate.add_argument("--checkpoint", choices=("best", "last"), default="best")
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--limit", type=positive, help="Maximum complete boards per split")
    evaluate.add_argument("--seed", type=nonnegative, default=42)
    evaluate.add_argument("--cell-budget", type=positive)
    evaluate.add_argument("--workers", type=nonnegative)
    from .dedicated import add_commands

    add_commands(commands)
    return parser


def _overrides(args, names):
    return {name: getattr(args, name) for name in names if getattr(args, name) is not None}


def _run_name(args):
    return args.run_name or f"{args.preset}_{args.model or DEFAULT_MODEL}_cosine"


def run_generate(args):
    from .dataset.generation_config import preset
    from .dataset.generator import generate_dataset

    destination = DATASETS_DIR / (args.dataset_name or args.preset)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists: {destination}")
    config = preset(args.preset, policy=args.policy, **_overrides(args, (*SPLITS, "seed")), workers=args.workers,
                    png_compression=args.png_compression, max_attempts=args.max_attempts, progress=args.progress)
    if args.normal_weight is not None or args.random_weight is not None:
        from dataclasses import replace
        weights = dict(config.gameplay_mode_weights)
        weights.update({mode.removesuffix("_weight"): value for mode, value in _overrides(args, ("normal_weight", "random_weight")).items()})
        config = replace(config, gameplay_mode_weights=weights)
    print(f"Generating {destination}: train={config.train}, val={config.val}, test={config.test}; "
          f"seed={config.seed}; workers={config.workers}", flush=True)
    report = generate_dataset(destination, config)
    print(json.dumps(report["totals"], indent=2))
    print(f"Generated dataset: {destination}")


def run_validate(args):
    from .dataset import validate_dataset

    destination = DATASETS_DIR / (args.dataset_name or args.preset)
    report = validate_dataset(destination, level=args.level)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Dataset: {destination}; level={args.level}; valid={report['valid']}")
        for split, result in report["splits"].items():
            print(f"{split}: {result['statistics']['boards']} validated annotations")
        for severity in ("warnings", "errors"):
            for finding in report[severity]:
                print(f"{severity}: {json.dumps(finding)}")
    return 0 if report["valid"] else 1


def training_config(args):
    from .config import TrainingConfig, load_config

    run_dir = RUNS_DIR / _run_name(args)
    options = _overrides(args, ("epochs", "device", "workers"))
    fresh_settings = _overrides(args, ("extraction_method", "context_aggregation", "cell_budget", "patience", "cosine_t_max", "seed",
                                       "learning_rate", "weight_decay", "cosine_eta_min"))
    if args.no_early_stopping and args.patience is not None:
        raise ValueError("--patience and --no-early-stopping cannot be combined")
    if args.resume:
        from .checkpoints import read_checkpoint

        if fresh_settings or args.no_early_stopping:
            raise ValueError("Resume recovers saved training settings; only --epochs, --device and --workers may change")
        saved = TrainingConfig.from_dict(read_checkpoint(run_dir / "last.pt")["config"])
        if Path(saved.run_dir) != run_dir.resolve():
            raise ValueError("Resume requires the original run directory")
        if args.model is not None and saved.architecture != ARCHITECTURES[args.model]:
            raise ValueError("Requested model differs from saved run")
        if args.dataset_name is not None and Path(saved.dataset_root) != (DATASETS_DIR / args.dataset_name).resolve():
            raise ValueError("Requested dataset differs from saved run")
        return replace(saved, **options)

    epochs = options.get("epochs", TRAINING_EPOCHS[args.preset])
    settings = dict(epochs=epochs, cosine_t_max=epochs, patience=TRAINING_PATIENCE[args.preset])
    settings.update(fresh_settings, **options)
    if args.no_early_stopping:
        settings["patience"] = None
    model = args.model or DEFAULT_MODEL
    template = load_config(PROJECT_ROOT / "configs" / f"{model}.toml")
    return replace(template, dataset_root=DATASETS_DIR / (args.dataset_name or args.preset),
                   run_dir=run_dir, **settings)


def run_train(args):
    from .experiment import run_experiment

    config = training_config(args)
    result = run_experiment(config, resume=args.resume)
    print(f"Training artifacts: {config.run_dir}; completed epochs={result.completed_epochs}; "
          f"best epoch={result.best_epoch}; best metric={result.best_metric:.6g}; stop={result.stopping_reason}")


def run_evaluate(args):
    from .checkpoints import read_checkpoint
    from .evaluation_runs import evaluate_run

    run_name = _run_name(args)
    run_dir = RUNS_DIR / run_name
    dataset_name = args.dataset_name or args.preset
    name = args.evaluation_name or f"{run_name}_{args.checkpoint}_on_{dataset_name}"
    if args.limit is not None and args.evaluation_name is None:
        name += f"_limit{args.limit}_seed{args.seed}"
    architecture = read_checkpoint(run_dir / f"{args.checkpoint}.pt")["architecture"]
    model = next((key for key, value in ARCHITECTURES.items() if value == architecture), None)
    if model is None or (args.model is not None and model != args.model):
        raise ValueError("Checkpoint architecture does not match model selection")
    result = evaluate_run(run_dir, DATASETS_DIR / dataset_name, EVALUATIONS_DIR, name,
                          model=model, checkpoint=args.checkpoint, device=args.device, limit=args.limit,
                          seed=args.seed, cell_budget=args.cell_budget, workers=args.workers)
    for split, report in result.reports.items():
        accuracy = report["classification"]["accuracy"]
        formatted = "unavailable" if accuracy is None else f"{accuracy:.2%}"
        timing = result.performance[split]
        rate = timing["cells_per_second"]
        throughput = "unavailable" if rate is None else f"{rate:.1f}"
        print(f"{split}: {report['num_boards']} boards; {report['supervised_cells']} supervised cells; "
              f"visible accuracy={formatted}; evaluation={timing['seconds']:.3f}s; "
              f"cells/s={throughput}")
    print(f"{'Reused' if result.reused else 'Saved'} evaluation: {EVALUATIONS_DIR / name}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "generate-content":
            from .dataset.atlases import generate_atlases
            options = vars(args).copy()
            del options["command"]
            manifest = generate_atlases(options.pop("atlas_root"), options.pop("dataset_root"), **options)
            print(json.dumps({key: manifest[key] for key in ("cells", "labels", "appearance_weights", "extraction_augmentation", "reference", "requested", "actual")}, indent=2))
            return
        if hasattr(args, "family"):
            from .dedicated import dispatch

            return dispatch(args)
        return {"generate": run_generate, "validate": run_validate, "train": run_train,
                "evaluate": run_evaluate}[args.command](args)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
