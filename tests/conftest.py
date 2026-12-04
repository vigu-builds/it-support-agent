import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from it_support_agent.agent import SupportAgent  # noqa: E402
from it_support_agent.config import get_settings  # noqa: E402
from it_support_agent.tools import build_services  # noqa: E402
from scripted_llm import ScriptedChatModel  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    """Settings pointing at a throw-away copy of the sample data."""
    data_dir = tmp_path / "data"
    shutil.copytree(ROOT / "data", data_dir, ignore=shutil.ignore_patterns("*.db"))
    return replace(get_settings(), data_dir=data_dir, database_path=tmp_path / "tickets.db", log_dir=tmp_path / "logs")


@pytest.fixture
def services(settings):
    return build_services(settings)


@pytest.fixture
def agent(settings, services):
    return SupportAgent(settings=settings, llm=ScriptedChatModel(), services=services)
