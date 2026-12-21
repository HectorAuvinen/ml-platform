import json

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import models as m
from . import schemas as s
from .config import get_settings
from .crud import commit, require, resource_router, serialize
from .db import get_session
from .model_registry import sync_ollama_models
from .ollama import OllamaError
from .ollama import chat as ollama_chat
from .storage import LocalArtifactStore

router = APIRouter(prefix="/api/v1")


def validate_feedback(session, body):
    require(session, m.Entry, body.entry_id)


def validate_version(session, body):
    require(session, m.Model, body.model_id)


def prevent_artifact_delete(obj):
    if obj.artifact_key:
        raise HTTPException(409, "Delete the artifact explicitly before deleting this version")


def handle_ollama_error(exc):
    raise HTTPException(502, "Ollama is unavailable or returned an invalid response") from exc


for path, model, schema, validator, deletion in [
    ("/entries", m.Entry, s.EntryInput, None, None),
    ("/datasets", m.Dataset, s.NamedInput, None, None),
    ("/feedback", m.Feedback, s.FeedbackInput, validate_feedback, None),
    ("/models", m.Model, s.NamedInput, None, None),
    ("/model-versions", m.ModelVersion, s.VersionInput, validate_version, prevent_artifact_delete),
    ("/prompts", m.Prompt, s.TextInput, None, None),
    ("/skills", m.Skill, s.TextInput, None, None),
]:
    router.include_router(resource_router(path, model, schema, validator, deletion))


@router.put("/datasets/{dataset_id}/entries/{entry_id}", status_code=204, tags=["datasets"])
def add_member(dataset_id: str, entry_id: str, session: Session = Depends(get_session)):
    require(session, m.Dataset, dataset_id)
    require(session, m.Entry, entry_id)
    # Composite primary key makes retries safe; catch concurrent insertion too.
    from sqlalchemy.exc import IntegrityError

    if not session.get(m.Membership, (dataset_id, entry_id)):
        session.add(m.Membership(dataset_id=dataset_id, entry_id=entry_id))
        try:
            session.commit()
        except IntegrityError:
            session.rollback()
            if not session.get(m.Membership, (dataset_id, entry_id)):
                raise HTTPException(409, "Membership references changed") from None
    return Response(status_code=204)


@router.delete("/datasets/{dataset_id}/entries/{entry_id}", status_code=204, tags=["datasets"])
def remove_member(dataset_id: str, entry_id: str, session: Session = Depends(get_session)):
    require(session, m.Dataset, dataset_id)
    membership = session.get(m.Membership, (dataset_id, entry_id))
    if membership:
        session.delete(membership)
        commit(session)
    return Response(status_code=204)


@router.get("/datasets/{dataset_id}/entries", tags=["datasets"])
def members(
    dataset_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    session: Session = Depends(get_session),
):
    require(session, m.Dataset, dataset_id)
    rows = session.scalars(
        select(m.Entry)
        .join(m.Membership)
        .where(m.Membership.dataset_id == dataset_id)
        .order_by(m.Entry.id)
        .offset(offset)
        .limit(limit)
    )
    return [serialize(row) for row in rows]


@router.get("/entries/{entry_id}/feedback", tags=["feedback"])
def entry_feedback(
    entry_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    session: Session = Depends(get_session),
):
    require(session, m.Entry, entry_id)
    rows = session.scalars(
        select(m.Feedback)
        .where(m.Feedback.entry_id == entry_id)
        .order_by(m.Feedback.id)
        .offset(offset)
        .limit(limit)
    )
    return [serialize(row) for row in rows]


@router.get("/datasets/{dataset_id}/export", tags=["datasets"])
def export(dataset_id: str, session: Session = Depends(get_session)):
    require(session, m.Dataset, dataset_id)
    # Own session for stream lifetime, including on FastAPI versions closing dependencies early.
    engine = session.get_bind()  # Honors test/dependency overrides.

    def generate():
        with Session(engine) as stream_session:
            statement = (
                select(m.Entry)
                .join(m.Membership)
                .where(m.Membership.dataset_id == dataset_id)
                .order_by(m.Entry.id)
                .execution_options(yield_per=100)
            )
            for entry in stream_session.scalars(statement):
                yield (
                    json.dumps(serialize(entry), default=str, ensure_ascii=False, allow_nan=False)
                    + "\n"
                )

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="dataset-{dataset_id}.jsonl"'},
    )


@router.post("/model-versions/{identifier}/artifact", tags=["model-versions"])
def upload_artifact(
    identifier: str, file: UploadFile = File(...), session: Session = Depends(get_session)
):
    obj = session.scalar(
        select(m.ModelVersion).where(m.ModelVersion.id == identifier).with_for_update()
    )
    if obj is None:
        raise HTTPException(404, "Record not found")
    if obj.artifact_key:
        raise HTTPException(409, "Artifact is immutable; create a new model version")
    settings = get_settings()
    storage = LocalArtifactStore(settings.artifact_dir)
    key, checksum, size = storage.save(file, settings.max_upload_bytes)
    obj.artifact_key, obj.sha256, obj.size_bytes = key, checksum, size
    try:
        commit(session)
    except Exception:
        storage.delete(key)
        raise
    return serialize(obj)


@router.get("/model-versions/{identifier}/artifact", tags=["model-versions"])
def download_artifact(identifier: str, session: Session = Depends(get_session)):
    obj = require(session, m.ModelVersion, identifier)
    if not obj.artifact_key:
        raise HTTPException(404, "No artifact attached")
    path = LocalArtifactStore(get_settings().artifact_dir).path(obj.artifact_key)
    if not path.is_file():
        raise HTTPException(503, "Artifact storage unavailable")
    return FileResponse(path, filename=f"{obj.id}.weights", media_type="application/octet-stream")


@router.delete("/model-versions/{identifier}/artifact", status_code=204, tags=["model-versions"])
def delete_artifact(identifier: str, session: Session = Depends(get_session)):
    obj = session.scalar(
        select(m.ModelVersion).where(m.ModelVersion.id == identifier).with_for_update()
    )
    if obj is None:
        raise HTTPException(404, "Record not found")
    key = obj.artifact_key
    obj.artifact_key = obj.sha256 = obj.size_bytes = None
    commit(session)
    # DB first: a crash may leave an orphan file, never a DB reference to a deleted file.
    if key:
        LocalArtifactStore(get_settings().artifact_dir).delete(key)
    return Response(status_code=204)


@router.post("/models/sync-ollama", tags=["models"])
def sync_models(session: Session = Depends(get_session)):
    try:
        models = sync_ollama_models(session)
        session.commit()
    except OllamaError as exc:
        session.rollback()
        handle_ollama_error(exc)
    return {"models": models}


@router.post("/model-versions/{identifier}/chat", tags=["models"])
def model_chat(identifier: str, body: s.ChatInput, session: Session = Depends(get_session)):
    version = require(session, m.ModelVersion, identifier)
    if version.format != "ollama":
        raise HTTPException(409, "This model version is not registered with Ollama")
    tag = version.provenance.get("tag")
    if not tag:
        raise HTTPException(409, "Ollama model tag is missing; sync models first")
    try:
        return ollama_chat(
            tag,
            [message.model_dump() for message in body.messages],
            body.options,
        )
    except OllamaError as exc:
        handle_ollama_error(exc)
