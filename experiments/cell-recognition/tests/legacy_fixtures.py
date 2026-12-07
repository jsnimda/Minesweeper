"""Historical sampling fixtures retained for sampling-policy tests."""

from pathlib import Path
import json

import pytest

from cell_recognition.dataset.sampling_config import SamplingConfig


@pytest.fixture
def historical_config():
    """Schema 2 policy saved by the historical smoke_shared_v2 dataset."""
    path = Path(__file__).parent / "fixtures" / "schema2_sampling.json"
    return SamplingConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
