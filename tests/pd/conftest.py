import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PD = ROOT / "pd"
if str(PD) not in sys.path:
    sys.path.insert(0, str(PD))


@pytest.fixture
def pd_dir():
    return PD


@pytest.fixture
def repo_root():
    return ROOT
