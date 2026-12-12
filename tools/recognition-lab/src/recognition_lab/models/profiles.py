"""Named snapshots of the model configuration in the application's QSettings."""
from uuid import uuid4

from grid_geometry.recognition.inference_policy import FULL_TILES, supported_inference_policy

from .configuration import MODEL_KEYS

CONFIG_KEYS = tuple(f'{key}/path' for key in MODEL_KEYS) + (
    'device', 'imgsz', 'confidence', 'padding', 'batch_size', 'inference_policy',
)
CONFIG_TYPES = {'imgsz': int, 'confidence': float, 'padding': int, 'batch_size': int}


def stored_inference_policy(value):
    """Legacy settings and unknown identifiers restore the original full plan."""
    return value if supported_inference_policy(value) else FULL_TILES


class ModelProfiles:
    def __init__(self, settings):
        self.settings = settings
        self.profiles = {}
        settings.beginGroup('model_profiles/items')
        try:
            for ident in settings.childGroups():
                settings.beginGroup(ident)
                try:
                    name = settings.value('name', '', type=str)
                    config = {key: settings.value('config/' + key, type=CONFIG_TYPES.get(key, str))
                              for key in CONFIG_KEYS}
                    config['inference_policy'] = stored_inference_policy(config['inference_policy'])
                    if name and all(value is not None for value in config.values()):
                        self.profiles[ident] = {'name': name, 'config': config}
                finally:
                    settings.endGroup()
        finally:
            settings.endGroup()
        self.selected = settings.value('model_profiles/selected', '', type=str)
        if self.selected not in self.profiles:
            self.selected = ''

    def validate_name(self, name, exclude=''):
        name = name.strip()
        if not name:
            raise ValueError('Profile name cannot be empty.')
        if any(ident != exclude and entry['name'].casefold() == name.casefold()
               for ident, entry in self.profiles.items()):
            raise ValueError('A profile with that name already exists.')
        return name

    def create(self, name, config):
        name = self.validate_name(name)
        ident = uuid4().hex
        self.profiles[ident] = {'name': name, 'config': dict(config)}
        self.write(ident)
        return ident

    def write(self, ident):
        entry = self.profiles[ident]
        prefix = 'model_profiles/items/' + ident + '/'
        self.settings.setValue(prefix + 'name', entry['name'])
        for key in CONFIG_KEYS:
            self.settings.setValue(prefix + 'config/' + key, entry['config'][key])

    def rename(self, ident, name):
        self.profiles[ident]['name'] = self.validate_name(name, ident)
        self.write(ident)

    def save(self, ident, config):
        self.profiles[ident]['config'] = dict(config)
        self.write(ident)

    def delete(self, ident):
        del self.profiles[ident]
        self.settings.remove('model_profiles/items/' + ident)

    def select(self, ident):
        self.selected = ident
        self.settings.setValue('model_profiles/selected', ident)
