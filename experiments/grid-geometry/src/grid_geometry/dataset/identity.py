"""Board identity exclusions shared by dataset generators."""

import json
from pathlib import Path


def read_excluded_ids(paths):
    """Read board IDs from JSON manifests, JSON ID lists or JSONL records."""
    result = set()
    for path in paths:
        path = Path(path)
        text = path.read_text(encoding='utf-8')
        if path.suffix == '.jsonl':
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text)
            if isinstance(data, dict) and 'samples' not in data:
                raise ValueError(f'identity source has no samples: {path}')
            records = data['samples'] if isinstance(data, dict) else data
        if not isinstance(records, list):
            raise ValueError(f'invalid identity source: {path}')
        for record in records:
            if isinstance(record, str):
                result.add(record)
            elif isinstance(record, dict):
                if record.get('board_id') is not None:
                    if not isinstance(record['board_id'], str) or not record['board_id']:
                        raise ValueError(f'invalid board identity in {path}')
                    result.add(record['board_id'])
                if 'board_ids' in record:
                    identities = record['board_ids']
                    if (not isinstance(identities, list)
                            or any(not isinstance(identity, str) or not identity for identity in identities)):
                        raise ValueError(f'invalid board identities in {path}')
                    result.update(identities)
            else:
                raise ValueError(f'invalid identity record in {path}')
    return result
