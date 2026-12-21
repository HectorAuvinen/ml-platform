import pytest
from fastapi.testclient import TestClient
from src.main.api.app import create_app


@pytest.fixture(scope="session")
def client() -> TestClient:
    app = create_app()
    return TestClient(app)
