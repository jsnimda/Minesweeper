"""Font inventory eligibility and marker-based preparation without network access."""
import pytest

from synthetic_scenes.assets.fonts import google
from synthetic_scenes.sampling.minesweeper import appearance_sampling, font_sampling


def test_inventory_counts_uniqueness_and_split_categories():
    inventory = google.FONT_FAMILIES
    families = {pool: [name for group in categories.values() for name in group]
                for pool, categories in inventory.items()}
    assert {pool: len(names) for pool, names in families.items()} == {
        'shared': 12, 'training': 18, 'validation': 7, 'test': 7,
    }
    assert len({name for names in families.values() for name in names}) == 44
    assert len(google.inventory_paths()) == 44
    policy = appearance_sampling.resolve_appearance_policy()
    assert policy['font_category_weights'] == {
        'sans_serif': .30, 'serif': .15, 'monospace': .15,
        'handwriting': .10, 'pixel': .20, 'display': .10,
    }
    for split, expected in (('train', {'shared', 'training'}), ('val', {'validation'}), ('test', {'test'})):
        eligible = {name for pool in expected for name in families[pool]}
        assert appearance_sampling._allowed_families(split, policy) == eligible
        assert len(eligible) == {'train': 30, 'val': 7, 'test': 7}[split]
        for category in font_sampling.FONT_CATEGORY_WEIGHTS:
            names = appearance_sampling._available_families(split, category, policy)
            assert names and set(names) <= eligible
    assert set(families['training']).isdisjoint(families['validation'] + families['test'])


def test_inventory_fingerprint_ignores_order_and_assignment():
    inventory = {'shared': {'serif': {'A': 'ofl/a', 'B': 'ofl/b'}}}
    rearranged = {'test': {'pixel': {'B': 'ofl/b'}}, 'training': {'sans_serif': {'A': 'ofl/a'}}}
    assert google.inventory_fingerprint(inventory) == google.inventory_fingerprint(rearranged)
    assert google.inventory_fingerprint(inventory) == google.inventory_fingerprint(
        {'test': {'pixel': {'B': 'ofl/b', 'A': 'ofl/a', 'duplicate': 'ofl/a'}}})
    for changed in (
        {'shared': {'serif': {'A': 'ofl/a'}}},
        {'shared': {'serif': {'A': 'ofl/a', 'B': 'ofl/b', 'C': 'ofl/c'}}},
        {'shared': {'serif': {'A': 'ofl/a', 'B': 'ofl/c'}}},
    ):
        assert google.inventory_fingerprint(inventory) != google.inventory_fingerprint(changed)


@pytest.fixture
def preparation(monkeypatch, tmp_path):
    source, destination = tmp_path / 'source', tmp_path / 'fonts'
    inventory = {
        'shared': {},
        'training': {'sans_serif': {'A': 'ofl/a', 'B': 'ofl/b'}},
    }
    monkeypatch.setattr(google, 'FONT_FAMILIES', inventory)
    monkeypatch.setattr(google, 'SOURCE', source)
    monkeypatch.setattr(google, 'DESTINATION', destination)
    calls = []
    def clone(*args): calls.append('clone')
    def checkout(*args): calls.append('checkout')
    monkeypatch.setattr(google, 'clone_repository', clone)
    monkeypatch.setattr(google, 'sparse_checkout', checkout)
    for directory in ('a', 'b'):
        folder = source / 'ofl' / directory
        folder.mkdir(parents=True)
        (folder / 'font.ttf').write_bytes(b'font')
        (folder / 'OFL.txt').write_text('license')
    return source, destination, calls


@pytest.mark.parametrize('old_marker', ['', 'outdated'])
def test_stale_marker_prepares_and_matching_marker_skips(preparation, old_marker):
    _, destination, calls = preparation
    destination.mkdir()
    (destination / '.complete').write_text(old_marker)
    google.download()
    assert (destination / '.complete').read_text() == google.inventory_fingerprint()
    assert (destination / 'a' / 'OFL.txt').read_text() == 'license'
    assert calls == ['clone', 'checkout']
    google.download()
    assert calls == ['clone', 'checkout']


def test_matching_marker_with_missing_or_empty_font_reprepares(preparation):
    _, destination, calls = preparation
    google.download()
    (destination / 'a' / 'font.ttf').write_bytes(b'')
    google.download()
    assert calls == ['clone', 'checkout', 'clone', 'checkout']
    assert (destination / 'a' / 'font.ttf').read_bytes() == b'font'


def test_failed_preparation_clears_marker(preparation, monkeypatch):
    _, destination, _ = preparation
    destination.mkdir()
    marker = destination / '.complete'
    marker.write_text(google.inventory_fingerprint())
    monkeypatch.setattr(google, 'clone_repository', lambda *args: (_ for _ in ()).throw(OSError('offline')))
    with pytest.raises(OSError, match='offline'):
        google.download()
    assert not marker.exists()


def test_missing_checkout_directory_refreshes_existing_source(preparation, monkeypatch):
    source, destination, calls = preparation
    missing = source / 'ofl' / 'b'
    missing.rename(source / 'b-backup')
    def git(*args):
        calls.append(args[2])
        if args[2] == 'checkout':
            (source / 'b-backup').rename(missing)
    monkeypatch.setattr(google, 'run_git', git)
    google.download()
    assert calls == ['clone', 'checkout', 'fetch', 'checkout', 'checkout']
    assert (destination / '.complete').read_text() == google.inventory_fingerprint()


def test_global_prepare_always_delegates_to_font_inventory(monkeypatch):
    from synthetic_scenes.assets import prepare
    calls = []
    for module in (prepare.artwork, prepare.photographs, prepare.minesweeper_windows7, prepare.google_fonts):
        monkeypatch.setattr(module, 'download', lambda: calls.append('download'))
    prepare.prepare()
    assert len(calls) == 4


def test_copy_failure_does_not_write_completion_marker(preparation, monkeypatch):
    _, destination, _ = preparation
    def fail(*args):
        raise OSError('copy failed')
    monkeypatch.setattr(google.shutil, 'copyfile', fail)
    with pytest.raises(OSError, match='copy failed'):
        google.download()
    assert not (destination / '.complete').exists()


def test_font_preparation_checks_stale_marker_automatically(preparation, monkeypatch):
    _, destination, calls = preparation
    destination.mkdir()
    (destination / '.complete').write_text('')
    monkeypatch.setattr(appearance_sampling, 'FONT_FAMILIES', google.FONT_FAMILIES)
    monkeypatch.setattr(appearance_sampling, '_family_weights', lambda family: (False, True))
    monkeypatch.setattr(appearance_sampling, 'local_font_path', lambda family: destination / 'a')
    policy = appearance_sampling.resolve_appearance_policy({'overrides': {'font_family': 'A'}})
    result = appearance_sampling.prepare_fonts(policy, ['train'])
    assert calls == ['clone', 'checkout']
    assert (destination / '.complete').read_text() == google.inventory_fingerprint()
    assert result['supported_bold'] == {'A': (False, True)}


def test_existing_font_directory_with_outdated_marker_adds_missing_families(preparation):
    _, destination, calls = preparation
    old_family = destination / 'a'
    old_family.mkdir(parents=True)
    (old_family / 'font.ttf').write_bytes(b'old font')
    (destination / '.complete').write_text('previous-inventory-fingerprint')
    assert not (destination / 'b').exists()

    google.download()

    assert calls == ['clone', 'checkout']
    assert (destination / 'a' / 'font.ttf').read_bytes() == b'font'
    assert (destination / 'b' / 'font.ttf').read_bytes() == b'font'
    assert (destination / '.complete').read_text() == google.inventory_fingerprint()
