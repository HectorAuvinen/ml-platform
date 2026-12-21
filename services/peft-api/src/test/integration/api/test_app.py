import pytest
from fastapi.testclient import TestClient
from src.main.api.app import create_app


def test_health_endpoint_returns_ok(client: TestClient):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": 200}
