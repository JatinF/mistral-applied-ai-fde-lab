from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from assist_lab.api import create_app
from assist_lab.generate import build_bench
from assist_lab.governance import Store


@pytest.fixture(scope="session")
def bench():
    return build_bench()


@pytest.fixture
def store(tmp_path: Path) -> Store:
    item = Store(tmp_path / "lab.db")
    yield item
    item.close()


@pytest.fixture
def client(tmp_path: Path):
    with TestClient(create_app(tmp_path / "api.db")) as test_client:
        yield test_client


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}
