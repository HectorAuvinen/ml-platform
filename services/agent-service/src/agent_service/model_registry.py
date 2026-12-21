from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import models as m
from . import ollama


def sync_ollama_models(session: Session) -> list[dict[str, Any]]:
    synced = []
    for details in ollama.list_models():
        tag = details["name"]
        model_name, version_name = tag.rsplit(":", 1) if ":" in tag else (tag, "latest")
        model = session.scalar(select(m.Model).where(m.Model.name == model_name))
        if model is None:
            model = m.Model(name=model_name, description="Ollama model", attributes={})
            session.add(model)
            session.flush()

        version = session.scalar(
            select(m.ModelVersion).where(
                m.ModelVersion.model_id == model.id,
                m.ModelVersion.version == version_name,
            )
        )
        provenance = {
            "provider": "ollama",
            "tag": tag,
            "digest": details.get("digest"),
            "size": details.get("size"),
            "modified_at": details.get("modified_at"),
            "details": details.get("details", {}),
        }
        if version is None:
            version = m.ModelVersion(
                model_id=model.id,
                version=version_name,
                format="ollama",
                provenance=provenance,
            )
            session.add(version)
            session.flush()
        else:
            version.format = "ollama"
            version.provenance = provenance
        synced.append(
            {
                "model_id": model.id,
                "name": model.name,
                "version_id": version.id,
                "version": version.version,
                "tag": tag,
            }
        )
    return synced
