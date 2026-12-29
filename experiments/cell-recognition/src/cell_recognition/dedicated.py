"""Shared entry points for dedicated surface comparison and content experiments."""

from dataclasses import fields
import json
from pathlib import Path

from . import comparison_runs, content_runs
from .data.comparison import PairCategory

COMPARISON = comparison_runs.ComparisonConfig
CONTENT = content_runs.ContentConfig
MODEL_C = "board-conditioned-comparison-v1"
ARCHITECTURES = {
    "comparison": tuple(comparison_runs.ARCHITECTURES),
    "content": (content_runs.ARCHITECTURE,),
}


def configure(family, run_dir, *, resume=False, **options):
    """Use last.pt for resume, preserving all settings except epochs and device."""
    config_type = COMPARISON if family == "comparison" else CONTENT
    if resume:
        if options.keys() - {"epochs", "device"}:
            raise ValueError("Resume uses last.pt. Only --epochs and --device may change")
        saved = inspect(family, run_dir)["config"]
        if Path(saved["run_dir"]).resolve() != Path(run_dir).resolve():
            raise ValueError("Resume requires the original run directory")
        return config_type(**(saved | options))
    if "dataset_root" not in options:
        raise ValueError("New training requires --dataset-root")
    run_dir = Path(run_dir).expanduser().resolve()
    options["dataset_root"] = Path(options["dataset_root"]).expanduser().resolve()
    if family == "comparison":
        if "architecture" not in options:
            raise ValueError("Comparison training requires --architecture")
        if "context_dropout" in options and options["architecture"] != MODEL_C:
            raise ValueError("--context-dropout requires board-conditioned-comparison-v1")
    return config_type(run_dir=run_dir, **options)


def inspect(family, run_dir, checkpoint="last"):
    reader = comparison_runs.inspect_comparison_run if family == "comparison" else content_runs.inspect_content_run
    return reader(run_dir, checkpoint)


def train(config, *, resume=False, progress=None):
    runner = comparison_runs.run_comparison_experiment if isinstance(config, COMPARISON) else content_runs.run_content_experiment
    return runner(config, resume=resume, progress=progress)


def evaluate(family, run_dir, split="test", checkpoint="best", device="auto", *, dataset_root=None, progress=False):
    runner = comparison_runs.evaluate_comparison_run if family == "comparison" else content_runs.evaluate_content_run
    return runner(run_dir, split, checkpoint, device, dataset_root=dataset_root, progress=progress)


def add_commands(commands):
    for family, config_type in (("comparison", COMPARISON), ("content", CONTENT)):
        description = "surface equality" if family == "comparison" else "cell content"
        defaults = {field.name: field.default for field in fields(config_type)}
        for action in ("train", "inspect", "evaluate"):
            parser = commands.add_parser(f"{action}-{family}", help=f"{action.title()} {description} model",
                                         allow_abbrev=False)
            parser.set_defaults(family=family, action=action)
            parser.add_argument("--run-dir", required=True, type=Path)
            if action != "train":
                parser.add_argument("--checkpoint", choices=("best", "last"),
                                    default="last" if action == "inspect" else "best")
                if action == "evaluate":
                    parser.add_argument("--dataset-root", type=Path, help="Validated relocation override")
                    parser.add_argument("--split", choices=("val", "test"), default="test")
                    parser.add_argument("--device", default="auto")
                continue

            parser.add_argument("--resume", action="store_true", help="Use last.pt. Only epochs and device may change")
            parser.add_argument("--dataset-root", type=Path)
            parser.add_argument("--architecture", choices=ARCHITECTURES[family],
                                help="Required for new comparison runs" if family == "comparison" else "Fixed content model")

            def option(name, **kwargs):
                default = defaults[name]
                help_text = kwargs.pop("help", "")
                parser.add_argument("--" + name.replace("_", "-"), help=f"{help_text} (fresh default: {default})",
                                    **kwargs)

            for name in ("epochs", "workers", "seed", "cosine_t_max"):
                option(name, type=int)
            for name in ("learning_rate", "weight_decay", "cosine_eta_min"):
                option(name, type=float)
            option("device", help="auto, cpu, mps, cuda or cuda:N")
            option("extraction_method", choices=("hybrid", "fractional"))
            option("scheduler", choices=("none", "cosine"))
            if family == "comparison":
                for name in ("batch_size", "pair_budget", "pair_seed"):
                    option(name, type=int)
                option("weights", nargs=len(PairCategory), type=float, help=" ".join(c.name for c in PairCategory))
                option("threshold", type=float)
                option("context_dropout", type=float, help="Model C only")
            else:
                option("cell_budget", type=int, help="Soft whole-board cell budget")
                parser.add_argument("--atlas-root", type=Path, help="Safe training atlases paired with --dataset-root")
                option("sampling_seed", type=int)
                parser.add_argument("--no-train-shuffle", dest="train_shuffle", action="store_false", default=None)


def print_progress(record):
    validation = record["validation"]
    metrics = validation.get("primary", validation)
    print(f"epoch {record['epoch']}/{record['total_epochs']} lr={record['learning_rate']:.6g} train_loss={record['train']['loss']:.6g} "
          f"val_loss={metrics['loss']:.6g} val_accuracy={metrics['accuracy']:.2%} "
          f"updates={record['train']['updates']} duration={record['duration']:.1f}s", flush=True)


def dispatch(args):
    options = {key: value for key, value in vars(args).items()
               if key not in ("command", "action", "family") and value is not None}
    if args.action == "train":
        config = configure(args.family, **options)
        print(f"{config.architecture} run={config.run_dir} epochs={config.epochs} "
              f"device={config.device} resume={args.resume}", flush=True)
        result = train(config, resume=args.resume, progress=print_progress)
        print(f"last epoch={result['completed_epochs']} best epoch={result['best_epoch']} "
              f"best validation loss={result['best_loss']:.6g}")
    elif args.action == "inspect":
        print(json.dumps(inspect(args.family, **options), indent=2))
    else:
        saved = inspect(args.family, args.run_dir, args.checkpoint)
        print(f"{saved['architecture']} run={args.run_dir} checkpoint={args.checkpoint} "
              f"epoch={saved['completed_epochs']} split={args.split}", flush=True)
        print(json.dumps(evaluate(args.family, progress=True, **options), indent=2))
