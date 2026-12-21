import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import get_settings


class OllamaError(Exception):
    pass


def _request(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    settings = get_settings()
    url = f"{settings.ollama_base_url.rstrip('/')}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=settings.ollama_timeout_seconds) as response:
            result = json.load(response)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
        raise OllamaError("Ollama request failed") from exc
    if not isinstance(result, dict) or "error" in result:
        raise OllamaError("Ollama returned an invalid response")
    return result


def list_models() -> list[dict[str, Any]]:
    response = _request("/api/tags")
    models = response.get("models")
    if not isinstance(models, list):
        raise OllamaError("Ollama response did not contain a model list")
    return [item for item in models if isinstance(item, dict) and isinstance(item.get("name"), str)]


def chat(tag: str, messages: list[dict[str, str]], options: dict[str, Any]) -> dict[str, Any]:
    return _request(
        "/api/chat",
        {"model": tag, "messages": messages, "options": options, "stream": False},
    )
