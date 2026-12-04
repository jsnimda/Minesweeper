"""Revision and cache behavior for artwork asset preparation."""

import json
from types import SimpleNamespace

import pytest

from synthetic_scenes.assets import git_download
from synthetic_scenes.assets.wallpapers import artwork

REVISION = "a" * 40


@pytest.mark.parametrize("cached", [False, True])
def test_pinned_clone_fetches_and_checks_out_revision(tmp_path, monkeypatch, cached):
    destination = tmp_path / "source"
    if cached:
        (destination / ".git").mkdir(parents=True)
    commands = []
    monkeypatch.setattr(git_download, "run_git", lambda *args: commands.append(args))
    monkeypatch.setattr(git_download.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="b" * 40 + "\n"))

    git_download.clone_repository("https://example.test/repo.git", destination, revision=REVISION)

    if not cached:
        assert commands[0][:6] == ("clone", "--quiet", "--depth", "1", "--filter=blob:none", "--no-checkout")
        assert commands[1] == ("-C", str(destination), "sparse-checkout", "init", "--no-cone")
    else:
        assert len(commands) == 2
    assert commands[-2] == ("-C", str(destination), "fetch", "--quiet", "--depth", "1", "origin", REVISION)
    assert commands[-1] == ("-C", str(destination), "checkout", "--quiet", "--detach", "FETCH_HEAD")


def test_matching_cached_revision_is_reused(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    commands = []
    monkeypatch.setattr(git_download, "run_git", lambda *args: commands.append(args))
    checks = []

    def rev_parse(*args, **kwargs):
        checks.append((args, kwargs))
        return SimpleNamespace(returncode=0, stdout=REVISION + "\n")

    monkeypatch.setattr(git_download.subprocess, "run", rev_parse)
    git_download.clone_repository("https://example.test/repo.git", tmp_path, revision=REVISION)
    assert checks == [((["git", "-C", str(tmp_path), "rev-parse", "--verify", "HEAD"],), {"capture_output": True, "text": True})]
    assert commands == []


def test_cached_artwork_is_reused_offline(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    (source / ".git").mkdir(parents=True)
    metadata = source / artwork.CATALOG_PATH
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps([
        {"type": "file", "size": 5, "name": "image.png", "path": "image.png", "sha": "sha"}
    ]))
    (source / "image.png").write_bytes(b"image")
    monkeypatch.setattr(artwork, "SOURCE", source)
    monkeypatch.setattr(artwork, "DESTINATION", destination)
    monkeypatch.setattr(git_download.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=artwork.REVISION + "\n"))
    monkeypatch.setattr(git_download, "run_git", lambda *args: pytest.fail("unexpected git network or checkout operation"))

    artwork.download(count=1)
    assert (destination / "image.png").read_bytes() == b"image"


def test_unpinned_cached_clone_does_not_run_git(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    commands = []
    monkeypatch.setattr(git_download, "run_git", lambda *args: commands.append(args))
    git_download.clone_repository("https://example.test/repo.git", tmp_path)
    assert commands == []


def test_catalog_pins_before_reading_cached_metadata(tmp_path, monkeypatch):
    metadata = tmp_path / artwork.CATALOG_PATH
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps([{"name": "stale"}]))
    calls = []

    def clone(repo, destination, revision):
        calls.append((repo, destination, revision))
        metadata.write_text(json.dumps([{"name": "pinned"}]))

    monkeypatch.setattr(artwork, "SOURCE", tmp_path)
    monkeypatch.setattr(artwork, "clone_repository", clone)
    assert artwork.catalog() == [{"name": "pinned"}]
    assert calls == [(artwork.REPO_URL, tmp_path, artwork.REVISION)]


def test_revision_change_invalidates_artwork_marker(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "image.png").write_bytes(b"image")
    marker = destination / ".complete"
    marker.write_text("1:42:old-revision")
    calls = []
    monkeypatch.setattr(artwork, "SOURCE", source)
    monkeypatch.setattr(artwork, "DESTINATION", destination)
    monkeypatch.setattr(artwork, "catalog", lambda: calls.append(True) or [
        {"type": "file", "size": 5, "name": "image.png", "path": "image.png", "sha": "sha"}
    ])

    artwork.download(count=1)
    assert (destination / "image.png").read_bytes() == b"image"
    assert marker.read_text() == f"1:42:{artwork.REVISION}"
    artwork.download(count=1)
    assert calls == [True]
