import json
from io import BytesIO
from unittest.mock import patch

from agent_service.config import get_settings
from agent_service.ollama import chat


def test_chat_requests_non_streaming_response(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "test-api-key-with-at-least-32-characters")
    get_settings.cache_clear()
    response = BytesIO(b'{"message":{"content":"hello"},"done":true}')
    with patch("agent_service.ollama.urlopen", return_value=response) as open_url:
        result = chat("qwen2.5-coder:1.5b", [{"role": "user", "content": "hello"}], {})
    get_settings.cache_clear()

    request = open_url.call_args.args[0]
    assert request.full_url.endswith("/api/chat")
    assert json.loads(request.data)["stream"] is False
    assert result["message"]["content"] == "hello"
