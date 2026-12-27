import json
from shutil import copytree

import pytest
import torch

from cell_recognition import cli, dedicated
from test_comparison_training import validated_config  # noqa: F401
from test_experiment import experiment_config  # noqa: F401


@pytest.mark.parametrize("family", dedicated.ARCHITECTURES)
def test_defaults(family, tmp_path):
    args = cli.build_parser().parse_args([f"train-{family}", "--run-dir", str(tmp_path / "run"),
                                         "--dataset-root", str(tmp_path / "data")])
    cls = dedicated.COMPARISON if family == "comparison" else dedicated.CONTENT
    config = cls(tmp_path / "data", tmp_path / "run", dedicated.ARCHITECTURES[family][0])
    for key, value in vars(args).items():
        if hasattr(config, key) and key not in ("dataset_root", "run_dir"):
            assert value is None


@pytest.mark.parametrize("options", [
    ["train-content", "--pair-budget", "8"],
    ["train-content", "--architecture", "direct-rgb-comparison-v1"],
    ["train-content", "--cell-budget", "0"],
    ["train-comparison", "--cell-budget", "8"],
    ["train-comparison", "--architecture", "direct-rgb-comparison-v1", "--context-dropout", "0"],
    ["train-comparison", "--architecture", "shared-spatial-comparison-v1", "--threshold", "2"],
    ["train-comparison", "--architecture", "direct-rgb-comparison-v1", "--weights", *["0"] * 6],
    ["train-comparison"],
])
def test_invalid(options, tmp_path):
    with pytest.raises(SystemExit):
        cli.main([*options, "--run-dir", str(tmp_path / "run"), "--dataset-root", str(tmp_path / "data")])
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("family", dedicated.ARCHITECTURES)
def test_explicit_cuda_unavailable(family, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    run = tmp_path / "run"
    with pytest.raises(SystemExit):
        cli.main([f"train-{family}", "--run-dir", str(run), "--dataset-root", str(tmp_path / "data"),
                  "--architecture", dedicated.ARCHITECTURES[family][0], "--device", "cuda"])
    assert "CUDA was requested" in capsys.readouterr().err
    assert not run.exists()


def notebook(family, root, run, mode, *, skip_training=False):
    path = cli.PROJECT_ROOT / "notebooks" / f"0{4 if family == 'comparison' else 5}_train_{family}.ipynb"
    cells = json.loads(path.read_text())["cells"]
    assert len([c for c in cells if "".join(c["source"]).startswith("## ")]) == 6
    namespace = {}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        assert not cell["outputs"] and cell["execution_count"] is None
        source = "".join(cell["source"])
        code = compile(source, str(path), "exec")
        if source.startswith("family ="):
            assert 'mode = "inspect"' in source
            if mode != "inspect":
                source = source.replace('mode = "inspect"', f'mode = "{mode}"')
            source = source.replace('PROJECT / "datasets" / "smoke"', repr(root))
            source = source.replace('PROJECT / "runs" / "smoke_' + family + '"', f'Path({str(run)!r})')
            source = source.replace("evaluation_root = None", "evaluation_root = dataset_root")
            source = source.replace('"val", "auto"', '"val", "cpu"')
            code = compile(source, str(path), "exec")
        if skip_training and source.startswith("if mode in"):
            continue
        exec(code, namespace)
    return namespace["report"]


@pytest.mark.parametrize("family,architecture", [(f, a) for f, names in dedicated.ARCHITECTURES.items()
                                                for a in names])
def test_cpu_workflows(family, architecture, validated_config, tmp_path, capsys):
    root = validated_config.dataset_root
    run = tmp_path / "cli"
    common = ["--run-dir", str(run)]
    start = [f"train-{family}", *common, "--dataset-root", root, "--architecture", architecture,
             "--epochs", "1", "--device", "cpu", "--scheduler", "cosine"]
    start += ["--pair-budget", "8"] if family == "comparison" else ["--cell-budget", "128"]
    cli.main(start)
    assert "epoch 1" in capsys.readouterr().out
    cli.main([f"inspect-{family}", *common])
    saved = json.loads(capsys.readouterr().out)
    assert saved["architecture"] == architecture
    assert saved["config"]["scheduler"] == "cosine"
    relocated = copytree(root, tmp_path / "relocated")
    cli.main([f"evaluate-{family}", *common, "--split", "val", "--device", "cpu",
              "--dataset-root", str(relocated)])
    report = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert report == notebook(family, str(relocated), run, "inspect", skip_training=True)
    assert report == notebook(family, str(relocated), run, "inspect")
    assert json.loads(json.dumps(dedicated.inspect(family, run))) == saved
    with pytest.raises(SystemExit):
        cli.main(start)
    other = "content" if family == "comparison" else "comparison"
    with pytest.raises(SystemExit):
        cli.main([f"inspect-{other}", *common])
    with pytest.raises(SystemExit):
        cli.main([f"train-{family}", *common, "--resume", "--workers", "1"])
    cli.main([f"train-{family}", *common, "--resume", "--epochs", "2"])
    assert dedicated.inspect(family, run)["completed_epochs"] == 2
    (run / "best.pt").unlink()
    cli.main([f"train-{family}", *common, "--resume"])
    assert (run / "best.pt").is_file()
    assert dedicated.inspect(family, run)["completed_epochs"] == 2


@pytest.mark.parametrize("family", dedicated.ARCHITECTURES)
def test_notebook_to_cli(family, validated_config, tmp_path, capsys):
    run = tmp_path / "notebook"
    notebook(family, validated_config.dataset_root, run, "new")
    capsys.readouterr()
    cli.main([f"inspect-{family}", "--run-dir", str(run)])
    assert json.loads(capsys.readouterr().out)["completed_epochs"] == 1
    cli.main([f"train-{family}", "--run-dir", str(run), "--resume", "--epochs", "2"])
    assert dedicated.inspect(family, run)["completed_epochs"] == 2
