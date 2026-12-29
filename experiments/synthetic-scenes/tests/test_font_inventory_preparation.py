"""Font inventory eligibility and marker-based preparation without network access."""
import pytest

from synthetic_scenes.assets.fonts import google


def test_inventory_counts_uniqueness_and_split_categories():
    from synthetic_scenes.sampling.constants.appearance.font import FONT_POOLS, pool_families

    inventory = google.FONT_FAMILIES
    assert {key: sum(map(len, groups.values())) for key, groups in inventory.items()} == {
        'sans_serif': 35, 'serif': 16, 'monospace': 14, 'pixel': 14, 'display': 12, 'handwriting': 10,
    }
    names = [name for groups in inventory.values() for families in groups.values() for name in families]
    assert len(names) == len(set(names)) == len(google.inventory_paths()) == 101
    assert inventory['handwriting']['marker']['Permanent Marker'] == 'apache/permanentmarker'
    assert inventory['monospace']['conventional']['Ubuntu Mono'] == 'ufl/ubuntumono'
    assert {pool: len(names) for pool, names in FONT_POOLS.items()} == {
        'shared': 18, 'training': 55, 'validation': 14, 'test': 14,
    }
    production = [name for pool in FONT_POOLS.values() for name in pool]
    assert sorted(production) == sorted(names)
    expected = {
        'sans_serif': (7, 20, 4, 4),
        'serif': (3, 9, 2, 2),
        'monospace': (2, 8, 2, 2),
        'pixel': (2, 8, 2, 2),
        'display': (2, 6, 2, 2),
        'handwriting': (2, 4, 2, 2),
    }
    for category, counts in expected.items():
        assert tuple(len(pool_families(pool, category)) for pool in FONT_POOLS) == counts
        assert {name for pool in FONT_POOLS for name in pool_families(pool, category)} == {
            name for group in inventory[category].values() for name in group
        }

    from synthetic_scenes.minesweeper.defaults import FONT_DEFAULTS
    assert len(FONT_DEFAULTS) == 6
    assert {value['font_family'] for value in FONT_DEFAULTS.values()} <= set(FONT_POOLS['shared'])


def test_inventory_fingerprint_ignores_order_and_assignment():
    inventory = {'shared': {'serif': {'A': 'ofl/a', 'B': 'ofl/b'}}}
    rearranged = {'pixel': {None: {'B': 'ofl/b'}}, 'sans_serif': {'rounded': {'A': 'ofl/a'}}}
    assert google.inventory_paths(rearranged) == ['ofl/a', 'ofl/b']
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
        'sans_serif': {None: {'A': 'ofl/a', 'B': 'ofl/b'}},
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


def test_generation_preparation_reuses_offline_inventory_and_refreshes(preparation, monkeypatch):
    from synthetic_scenes.assets import prepare_generation_assets

    source, destination, calls = preparation
    prepare_generation_assets()
    assert calls == ['clone', 'checkout']

    def offline(*args):
        raise OSError('offline')

    monkeypatch.setattr(google, 'clone_repository', offline)
    prepare_generation_assets()
    (destination / 'a' / 'font.ttf').unlink()
    with pytest.raises(OSError, match='offline'):
        prepare_generation_assets()
    assert not (destination / '.complete').exists()

    monkeypatch.setattr(google, 'clone_repository', lambda *args: calls.append('clone'))
    prepare_generation_assets()
    folder = source / 'ofl' / 'c'
    folder.mkdir()
    (folder / 'font.ttf').write_bytes(b'font')
    google.FONT_FAMILIES['sans_serif'][None]['C'] = 'ofl/c'
    prepare_generation_assets()
    assert (destination / 'c' / 'font.ttf').exists()
    assert calls == ['clone', 'checkout'] * 3
