from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


json_type = JSON().with_variant(JSONB(), "postgresql")


class Record:
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class Entry(Record, Base):
    __tablename__ = "entries"
    kind: Mapped[str] = mapped_column(String(64), index=True)
    content: Mapped[dict] = mapped_column(json_type)
    attributes: Mapped[dict] = mapped_column(json_type, default=dict)
    tags: Mapped[list] = mapped_column(json_type, default=list)


class Dataset(Record, Base):
    __tablename__ = "datasets"
    name: Mapped[str] = mapped_column(String(200), unique=True)
    description: Mapped[str] = mapped_column(Text, default="")
    attributes: Mapped[dict] = mapped_column(json_type, default=dict)


class Membership(Base):
    __tablename__ = "dataset_entries"
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True
    )
    entry_id: Mapped[str] = mapped_column(
        ForeignKey("entries.id", ondelete="CASCADE"), primary_key=True
    )


class Feedback(Record, Base):
    __tablename__ = "feedback"
    entry_id: Mapped[str] = mapped_column(ForeignKey("entries.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    payload: Mapped[dict] = mapped_column(json_type)


class Model(Record, Base):
    __tablename__ = "models"
    name: Mapped[str] = mapped_column(String(200), unique=True)
    description: Mapped[str] = mapped_column(Text, default="")
    attributes: Mapped[dict] = mapped_column(json_type, default=dict)


class ModelVersion(Record, Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("model_id", "version"),)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id", ondelete="RESTRICT"), index=True)
    version: Mapped[str] = mapped_column(String(100))
    format: Mapped[str] = mapped_column(String(64))
    base_model: Mapped[str | None] = mapped_column(String(500))
    provenance: Mapped[dict] = mapped_column(json_type, default=dict)
    artifact_key: Mapped[str | None] = mapped_column(String(100))
    sha256: Mapped[str | None] = mapped_column(String(64))
    size_bytes: Mapped[int | None]


class Prompt(Record, Base):
    __tablename__ = "prompts"
    name: Mapped[str] = mapped_column(String(200), unique=True)
    content: Mapped[str] = mapped_column(Text)
    attributes: Mapped[dict] = mapped_column(json_type, default=dict)


class Skill(Record, Base):
    __tablename__ = "skills"
    name: Mapped[str] = mapped_column(String(200), unique=True)
    content: Mapped[str] = mapped_column(Text)
    attributes: Mapped[dict] = mapped_column(json_type, default=dict)
