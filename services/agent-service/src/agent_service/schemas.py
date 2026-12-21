from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EntryInput(Input):
    kind: str = Field(min_length=1, max_length=64)
    content: dict[str, Any]
    attributes: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class NamedInput(Input):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    attributes: dict[str, Any] = Field(default_factory=dict)


class TextInput(Input):
    name: str = Field(min_length=1, max_length=200)
    content: str
    attributes: dict[str, Any] = Field(default_factory=dict)


class FeedbackInput(Input):
    entry_id: str
    kind: Literal["score", "reward", "correction", "preference", "comment"]
    payload: dict[str, Any]

    @model_validator(mode="after")
    def validate_payload(self):
        p = self.payload
        if self.kind in {"score", "reward"}:
            value = p.get("value")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("score/reward payload requires a numeric value")
            import math

            if not math.isfinite(value):
                raise ValueError("value must be finite")
        required = {
            "correction": ("response",),
            "preference": ("chosen", "rejected"),
            "comment": ("text",),
        }
        for key in required.get(self.kind, ()):
            if not isinstance(p.get(key), str) or not p[key]:
                raise ValueError(f"payload requires nonempty {key}")
        return self


class VersionInput(Input):
    model_id: str
    version: str = Field(min_length=1, max_length=100)
    format: str = Field(min_length=1, max_length=64)
    base_model: str | None = Field(default=None, max_length=500)
    provenance: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(Input):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatInput(Input):
    messages: list[ChatMessage] = Field(min_length=1)
    options: dict[str, Any] = Field(default_factory=dict)
