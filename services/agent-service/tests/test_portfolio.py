from unittest.mock import patch

from test_api import client  # noqa: F401

from agent_service.config import get_settings


def test_portfolio_consent_and_curated_export(client, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AGENT_PORTFOLIO_CHAT_ENABLED", "true")
    monkeypatch.setenv("AGENT_PORTFOLIO_MIN_INTERVAL_SECONDS", "0")
    get_settings.cache_clear()
    payload = {"messages": [{"role": "user", "content": "What is PEFT?"}]}
    with patch("agent_service.portfolio.chat", return_value={"message": {"content": "Adapters"}}):
        assert client.post("/api/portfolio-chat", json=payload).json() == {"message": "Adapters"}
        assert client.get("/api/v1/entries").json() == []
        assert (
            client.post("/api/portfolio-chat", json={**payload, "contribute": True}).status_code
            == 200
        )
    entry = client.get("/api/v1/entries").json()[0]
    assert entry["attributes"]["training_consent"] is True
    dataset = client.post("/api/v1/datasets", json={"name": "Reviewed"}).json()
    dataset_id = dataset["id"]
    client.put(f"/api/v1/datasets/{dataset_id}/entries/{entry['id']}")
    export = f"/api/v1/portfolio-training/{dataset_id}/export"
    assert client.get(export).text == ""
    client.post(
        "/api/v1/feedback",
        json={
            "entry_id": entry["id"],
            "kind": "correction",
            "payload": {"response": "Parameter-efficient fine-tuning."},
        },
    )
    assert "Parameter-efficient fine-tuning." in client.get(export).text
    assert client.get(export, headers={"Authorization": ""}).status_code == 401
    assert (
        client.post(
            "/api/portfolio-chat", json={"messages": [{"role": "system", "content": "bad"}]}
        ).status_code
        == 422
    )


def test_portfolio_disabled(client):  # noqa: F811
    assert (
        client.post(
            "/api/portfolio-chat", json={"messages": [{"role": "user", "content": "hello"}]}
        ).status_code
        == 404
    )
