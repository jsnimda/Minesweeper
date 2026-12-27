import json
from shutil import copytree

import pytest
import torch

from cell_recognition import cli, dedicated
from cell_recognition.checkpoints import REFERENCE_EXTRACTOR, TORCH_EXTRACTOR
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
    output = capsys.readouterr()
    assert "epoch 1/1" in output.out
    assert "train epoch 1/1" in output.err and "validation epoch 1/1" in output.err
    training_output = output
    cli.main([f"inspect-{family}", *common])
    saved = json.loads(capsys.readouterr().out)
    assert saved["architecture"] == architecture
    assert saved["config"]["scheduler"] == "cosine"
    assert saved["config"]["extraction_implementation"] == TORCH_EXTRACTOR
    relocated = copytree(root, tmp_path / "relocated")
    cli.main([f"evaluate-{family}", *common, "--split", "val", "--device", "cpu",
              "--dataset-root", str(relocated)])
    output = capsys.readouterr()
    assert "evaluation val" in output.err
    evaluation_output = output
    report = json.loads(output.out.split("\n", 1)[1])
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
    print(training_output.err, training_output.out, evaluation_output.err)
    assert (run / "best.pt").is_file()
    assert dedicated.inspect(family, run)["completed_epochs"] == 2


@pytest.mark.parametrize("family", dedicated.ARCHITECTURES)
def test_notebook_to_cli(family, validated_config, tmp_path, capsys):
    run = tmp_path / "notebook"
    notebook(family, validated_config.dataset_root, run, "new")
    output = capsys.readouterr()
    assert "train epoch 1/1" in output.err and "evaluation val" in output.err
    cli.main([f"inspect-{family}", "--run-dir", str(run)])
    assert json.loads(capsys.readouterr().out)["completed_epochs"] == 1
    cli.main([f"train-{family}", "--run-dir", str(run), "--resume", "--epochs", "2"])
    assert dedicated.inspect(family, run)["completed_epochs"] == 2


@pytest.fixture
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("family,architecture", [(f, a) for f, names in dedicated.ARCHITECTURES.items()
                                                for a in names])
@pytest.mark.usefixtures("single_thread")
def test_reporting_equivalence(family, architecture, validated_config, tmp_path, capsys, monkeypatch):
    original = torch.utils.data.DataLoader.__iter__

    def record_order(loader):
        for batch in original(loader):
            if family == "comparison":
                order.append([(s.board.metadata.sample_id, s.pair_indices.tolist()) for s in batch])
            else:
                order.append([m.sample_id for m in batch.metadata])
            yield batch

    monkeypatch.setattr(torch.utils.data.DataLoader, "__iter__", record_order)
    results = []
    for name, callback in (("shown", dedicated.print_progress), ("quiet", None)):
        order = []
        run = tmp_path / name
        config = dedicated.configure(family, run, dataset_root=validated_config.dataset_root,
                                     architecture=architecture, epochs=1, device="cpu")
        dedicated.train(config, progress=callback)
        config = dedicated.configure(family, run, resume=True, epochs=2)
        result = dedicated.train(config, resume=True, progress=callback)
        evaluation = dedicated.evaluate(family, run, "val", device="cpu", progress=bool(callback))
        output = capsys.readouterr()
        if callback:
            for desc in ("train epoch 1/1", "validation epoch 2/2", "evaluation val"):
                assert desc in output.err
            assert "duration=" in output.out and "updates=" in output.out
            assert ("context_free_accuracy" in output.err) == (architecture == dedicated.MODEL_C)
        else:
            assert not output.err and not output.out
        results.append((result, evaluation, order))
    for field in ("history", "updates", "best_epoch", "best_loss"):
        assert results[0][0][field] == results[1][0][field]
    assert results[0][1] == results[1][1]
    assert results[0][2] == results[1][2]
    for checkpoint in ("best.pt", "last.pt"):
        shown, quiet = (torch.load(tmp_path / name / checkpoint, weights_only=True)
                        for name in ("shown", "quiet"))
        assert shown["completed_epochs"] == quiet["completed_epochs"]
        for key, value in shown["model_state"].items():
            assert torch.equal(value, quiet["model_state"][key])


def test_progress_cleanup(monkeypatch, capsys):
    from test_content_training import Batches, batch, evaluate_content, AdaptiveContentNet

    model = AdaptiveContentNet()
    data = Batches([batch([0], 13, [False]), batch([0, 1], 17), batch([9], 21)])
    from cell_recognition import _progress

    monkeypatch.setattr(_progress, "perf_counter", iter(range(10)).__next__)
    config = dedicated.CONTENT("data", "run")
    result = evaluate_content(model, data, config, description="validation")
    output = capsys.readouterr().err
    assert "3/3" in output and "21×21" in output
    assert f"objective={result['loss']:.4f}" in output
    assert f"accuracy={result['accuracy']:.2%}" in output
    assert "cells_per_s=1.0" in output

    def fail(*args):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(RuntimeError, match="forward failed"):
        evaluate_content(model, data, config, description="validation")
    assert capsys.readouterr().err.endswith("\n")


@pytest.mark.parametrize("family", dedicated.ARCHITECTURES)
def test_legacy_extraction(family, validated_config, tmp_path):
    run = tmp_path / "legacy"
    config = dedicated.configure(family, run, dataset_root=validated_config.dataset_root,
                                 architecture=dedicated.ARCHITECTURES[family][0], device="cpu",
                                 epochs=1, extraction_implementation=REFERENCE_EXTRACTOR)
    dedicated.train(config)
    for name in ("best.pt", "last.pt"):
        path = run / name
        state = torch.load(path, weights_only=True)
        del state["config"]["extraction_implementation"]
        torch.save(state, path)
    resumed = dedicated.configure(family, run, resume=True, epochs=2)
    assert resumed.extraction_implementation == REFERENCE_EXTRACTOR
    assert dedicated.evaluate(family, run, "val", device="cpu")
    dedicated.train(resumed, resume=True)
    for checkpoint in ("best", "last"):
        assert dedicated.inspect(family, run, checkpoint)["config"]["extraction_implementation"] == REFERENCE_EXTRACTOR
