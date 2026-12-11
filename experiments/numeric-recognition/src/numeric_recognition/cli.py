"""Command-line access to numeric recognition workflows."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .config import TRAINING_PRESETS, TrainingConfig, preset as training_preset
from .dataset.generation_config import PRESETS, SPLITS, default_sampling_policy, preset as generation_preset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / 'datasets'
RUNS_DIR = PROJECT_ROOT / 'runs'


def directory_name(value):
    if not value or Path(value).name != value or value in ('.', '..') or '\\' in value:
        raise argparse.ArgumentTypeError('Choose a single dataset/run directory name')
    return value


def build_parser():
    parser = argparse.ArgumentParser(description='Generate, validate and train numeric recognition datasets.')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('generate', 'validate', 'train'):
        command = commands.add_parser(name)
        command.add_argument('--preset', choices=tuple(TRAINING_PRESETS if name == 'train' else PRESETS), default='smoke')
        command.add_argument('--dataset-name', type=directory_name)
        command.add_argument('--progress', action=argparse.BooleanOptionalAction, default=True)
        if name == 'generate':
            for option in (*SPLITS, 'seed', 'workers', 'max_attempts', 'png_compression'):
                command.add_argument('--' + option.replace('_', '-'), type=int)
            for option in ('controlled_probability', 'numeric_mixed_probability', 'min_ink_height', 'min_ink_width'):
                command.add_argument('--' + option.replace('_', '-'), type=float)
        elif name == 'validate':
            command.add_argument('--level', choices=('metadata', 'images'), default='images')
        else:
            command.add_argument('--run-name', type=directory_name)
            command.add_argument('--resume', action='store_true', help='Recover saved settings; only epochs may increase')
            command.add_argument('--no-early-stopping', action='store_true')
            command.add_argument('--device')
            command.add_argument('--scheduler', choices=('none', 'cosine'))
            for option in ('epochs', 'cosine_t_max', 'batch_size', 'patience', 'workers', 'seed'):
                command.add_argument('--' + option.replace('_', '-'), type=int)
            for option in ('learning_rate', 'weight_decay', 'cosine_eta_min', 'warmup_fraction',
                           'warmup_start_factor', 'gradient_clip_norm'):
                command.add_argument('--' + option.replace('_', '-'), type=float)
    return parser


def _overrides(args, names):
    return {name: getattr(args, name) for name in names if getattr(args, name) is not None}


def generation_config(args):
    options = _overrides(args, (*SPLITS, 'seed', 'workers', 'max_attempts', 'png_compression',
                                'controlled_probability', 'min_ink_height', 'min_ink_width'))
    sampling = default_sampling_policy()
    if args.numeric_mixed_probability is not None:
        sampling = replace(sampling, game_ui=replace(sampling.game_ui,
                           numeric_mixed_probability=args.numeric_mixed_probability))
    return generation_preset(args.preset, progress=args.progress, sampling=sampling, **options)


def training_config(args):
    dataset = DATASETS_DIR / (args.dataset_name or args.preset)
    run = RUNS_DIR / (args.run_name or args.preset)
    options = _overrides(args, ('epochs', 'cosine_t_max', 'batch_size', 'patience', 'workers', 'seed',
                                'device', 'scheduler', 'learning_rate', 'weight_decay', 'cosine_eta_min',
                                'warmup_fraction', 'warmup_start_factor', 'gradient_clip_norm'))
    if args.no_early_stopping:
        if args.patience is not None:
            raise ValueError('--patience and --no-early-stopping cannot be combined')
        options['patience'] = None
    if args.resume:
        from .checkpoints import read_checkpoint
        if options.keys() - {'epochs'}:
            raise ValueError('Resume recovers saved settings; only --epochs may change')
        saved = TrainingConfig.from_dict(read_checkpoint(run / 'last.pt')['config'])
        if Path(saved.run_dir) != run.resolve():
            raise ValueError('Resume requires the original run directory')
        if args.dataset_name is not None and Path(saved.dataset_root) != dataset.resolve():
            raise ValueError('Requested dataset differs from saved run')
        return replace(saved, **options)
    return training_preset(args.preset, dataset, run, **options)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == 'generate':
            from .dataset.generator import generate_dataset
            from synthetic_scenes.assets.fonts.google import download as prepare_font_assets
            config = generation_config(args)
            destination = DATASETS_DIR / (args.dataset_name or args.preset)
            if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
                raise FileExistsError(f'Destination is not empty: {destination}')
            prepare_font_assets()
            print(generate_dataset(destination, config))
        elif args.command == 'validate':
            from .dataset.validation import validate_dataset
            datasets, sizes = validate_dataset(DATASETS_DIR / (args.dataset_name or args.preset),
                                                verify_images=args.level == 'images', progress=args.progress)
            print(json.dumps({split: {'samples': len(dataset), 'image_bytes': sizes[split]}
                              for split, dataset in datasets.items()}, indent=2))
        else:
            from .experiment import fit
            config = training_config(args)
            print(json.dumps(config.to_dict(), indent=2), flush=True)
            print(json.dumps(fit(config, resume=args.resume, progress=args.progress), indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
