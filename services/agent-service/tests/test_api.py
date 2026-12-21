import hashlib
import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from agent_service.config import get_settings
from agent_service.db import get_session
from agent_service.main import app
from agent_service.models import Base

KEY = "test-key-with-at-least-32-characters"


@pytest.fixture
def client(tmp_path, monkeypatch):
    url = os.getenv("AGENT_TEST_DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setenv("AGENT_DATABASE_URL", url)
    monkeypatch.setenv("AGENT_API_KEY", KEY)
    monkeypatch.setenv("AGENT_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("AGENT_MAX_UPLOAD_BYTES", "1024")
    get_settings.cache_clear()
    engine = create_engine(url)
    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def foreign_keys(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")

    # Dedicated disposable test DB only.
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    def sessions():
        with Session(engine, expire_on_commit=False) as session:
            yield session

    app.dependency_overrides[get_session] = sessions
    with TestClient(app, headers={"Authorization": f"Bearer {KEY}"}) as c:
        yield c
    app.dependency_overrides.clear()
    Base.metadata.drop_all(engine)
    engine.dispose()
    get_settings.cache_clear()


def create(client, resource, body):
    response = client.post("/api/v1/" + resource, json=body)
    assert response.status_code == 201, response.text
    return response.json()


def test_auth_and_schema(client):
    assert client.get("/api/v1/entries", headers={"Authorization": ""}).status_code == 401
    assert client.get("/docs").status_code == 200
    assert client.get("/health/live").json() == {"status": "ok"}
    assert client.get("/health/ready").json() == {"status": "ok"}
    schema = client.get("/openapi.json").json()
    assert schema["paths"]["/api/v1/entries"]["post"]["security"]
    assert client.get("/api/v1/entries?limit=999").status_code == 422


def test_entries_datasets_and_feedback(client):
    entry = create(client, "entries", {"kind": "conversation", "content": {"messages": []}})
    dataset = create(client, "datasets", {"name": "training"})
    path = f"/api/v1/datasets/{dataset['id']}/entries/{entry['id']}"
    assert client.put(path).status_code == 204
    assert client.put(path).status_code == 204
    assert len(client.get(path.rsplit("/", 1)[0]).json()) == 1
    exported = client.get(f"/api/v1/datasets/{dataset['id']}/export")
    import json

    assert json.loads(exported.text)["id"] == entry["id"]
    feedback = create(
        client, "feedback", {"entry_id": entry["id"], "kind": "score", "payload": {"value": 0.8}}
    )
    assert client.get(f"/api/v1/entries/{entry['id']}/feedback").json()[0]["id"] == feedback["id"]
    assert (
        client.post(
            "/api/v1/feedback", json={"entry_id": entry["id"], "kind": "reward", "payload": {}}
        ).status_code
        == 422
    )
    assert (
        client.put(
            f"/api/v1/entries/{entry['id']}", json={"kind": "text", "content": {"text": "edited"}}
        ).status_code
        == 200
    )
    assert client.get(f"/api/v1/entries/{entry['id']}").json()["content"] == {"text": "edited"}
    assert client.delete(f"/api/v1/entries/{entry['id']}").status_code == 204
    assert client.get(f"/api/v1/feedback/{feedback['id']}").status_code == 404
    assert client.get(path.rsplit("/", 1)[0]).json() == []
    assert client.delete(f"/api/v1/datasets/{dataset['id']}").status_code == 204


def test_artifact_lifecycle(client):
    model = create(client, "models", {"name": "bespoke"})
    version = create(
        client, "model-versions", {"model_id": model["id"], "version": "v1", "format": "gguf"}
    )
    path = f"/api/v1/model-versions/{version['id']}"
    response = client.post(path + "/artifact", files={"file": ("model.gguf", b"weights")})
    assert response.status_code == 200, response.text
    assert response.json()["sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert client.get(path + "/artifact").content == b"weights"
    assert client.post(path + "/artifact", files={"file": ("x", b"other")}).status_code == 409
    assert client.delete(path).status_code == 409
    assert client.delete(f"/api/v1/models/{model['id']}").status_code == 409
    assert client.delete(path + "/artifact").status_code == 204
    assert client.get(path + "/artifact").status_code == 404
    assert client.delete(path).status_code == 204
    assert client.delete(f"/api/v1/models/{model['id']}").status_code == 204


@patch(
    "agent_service.model_registry.ollama.list_models",
    return_value=[
        {
            "name": "qwen2.5-coder:1.5b",
            "digest": "test-digest",
            "size": 123,
            "modified_at": "2026-01-01T00:00:00Z",
            "details": {"family": "qwen2"},
        }
    ],
)
def test_ollama_registry_sync_and_chat(list_models, client):
    response = client.post("/api/v1/models/sync-ollama")
    assert response.status_code == 200, response.text
    model = response.json()["models"][0]
    assert model["name"] == "qwen2.5-coder"
    assert model["tag"] == "qwen2.5-coder:1.5b"
    list_models.assert_called_once()

    # Repeated synchronization updates the same registry record instead of duplicating it.
    assert client.post("/api/v1/models/sync-ollama").json() == response.json()
    assert len(client.get("/api/v1/models").json()) == 1

    with patch(
        "agent_service.api.ollama_chat",
        return_value={"message": {"role": "assistant", "content": "hello"}, "done": True},
    ) as generate:
        chat = client.post(
            f"/api/v1/model-versions/{model['version_id']}/chat",
            json={"messages": [{"role": "user", "content": "say hello"}]},
        )
    assert chat.status_code == 200, chat.text
    assert chat.json()["message"]["content"] == "hello"
    generate.assert_called_once_with(
        "qwen2.5-coder:1.5b", [{"role": "user", "content": "say hello"}], {}
    )


def test_upload_limit(client, tmp_path):
    model = create(client, "models", {"name": "small"})
    version = create(
        client, "model-versions", {"model_id": model["id"], "version": "1", "format": "safetensors"}
    )
    path = f"/api/v1/model-versions/{version['id']}/artifact"
    assert client.post(path, files={"file": ("x", b"x" * 1025)}).status_code == 413
    assert client.post(path, files={"file": ("x", b"")}).status_code == 422
    assert list((tmp_path / "artifacts").iterdir()) == []


@pytest.mark.parametrize(
    "resource,body",
    [
        ("prompts", {"name": "system", "content": "Be concise"}),
        ("skills", {"name": "debug", "content": "Inspect logs"}),
    ],
)
def test_text_crud(client, resource, body):
    record = create(client, resource, body)
    path = f"/api/v1/{resource}/{record['id']}"
    assert client.get(path).json()["content"] == body["content"]
    assert client.post("/api/v1/" + resource, json=body).status_code == 409
    assert client.put(path, json={**body, "content": "updated"}).json()["content"] == "updated"
    assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404
