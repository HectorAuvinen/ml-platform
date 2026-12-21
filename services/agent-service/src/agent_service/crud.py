from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .db import get_session


def serialize(obj):
    return {column.key: getattr(obj, column.key) for column in inspect(type(obj)).columns}


def require(session, model, identifier):
    obj = session.get(model, identifier)
    if obj is None:
        raise HTTPException(404, "Record not found")
    return obj


def commit(session):
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(409, "Duplicate record or conflicting reference") from None


def resource_router(path, model, schema, validate=None, before_delete=None):
    router = APIRouter(prefix=path, tags=[path.strip("/")])

    @router.post("", status_code=201, name=f"create_{model.__name__}")
    def create(body: schema, session: Session = Depends(get_session)):
        if validate:
            validate(session, body)
        obj = model(**body.model_dump())
        session.add(obj)
        commit(session)
        return serialize(obj)

    @router.get("", name=f"list_{model.__name__}")
    def list_records(
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=200),
        session: Session = Depends(get_session),
    ):
        rows = session.scalars(
            select(model).order_by(model.created_at, model.id).offset(offset).limit(limit)
        )
        return [serialize(row) for row in rows]

    @router.get("/{identifier}", name=f"get_{model.__name__}")
    def get(identifier: str, session: Session = Depends(get_session)):
        return serialize(require(session, model, identifier))

    @router.put("/{identifier}", name=f"replace_{model.__name__}")
    def replace(identifier: str, body: schema, session: Session = Depends(get_session)):
        obj = require(session, model, identifier)
        if validate:
            validate(session, body)
        for key, value in body.model_dump().items():
            setattr(obj, key, value)
        commit(session)
        return serialize(obj)

    @router.delete("/{identifier}", status_code=204, name=f"delete_{model.__name__}")
    def delete(identifier: str, session: Session = Depends(get_session)):
        obj = require(session, model, identifier)
        if before_delete:
            before_delete(obj)
        session.delete(obj)
        commit(session)
        return Response(status_code=204)

    return router
