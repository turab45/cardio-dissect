import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_configure(config):
    config.addinivalue_line("markers", "data: needs MRI data and checkpoints under CINEMA_RESULTS_ROOT")


def pytest_collection_modifyitems(items):
    if not os.environ.get("CINEMA_RESULTS_ROOT"):
        for item in items:
            if "data" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="CINEMA_RESULTS_ROOT is not set"))
