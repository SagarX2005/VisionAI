"""Project metadata in SQL (SQLite by default, Postgres via DATABASE_URL)."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import datetime, timezone

from sqlmodel import Field, Session, SQLModel, create_engine

from visionflow.config import database_url

_engine = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Project(SQLModel, table=True):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex, primary_key=True)
    name: str
    created_at: datetime = Field(default_factory=_utcnow)
    spec_json: str | None = None
    spec_approved: bool = False  # human gate 1
    dataset_uploaded: bool = False
    review_approved: bool = False  # human gate 3: engineer sign-off before delivery
    status: str = "created"
    # created | spec_ready | spec_approved | dataset_uploaded | analyzed | running |
    # delivered_for_review | blocked | failed | approved_for_delivery


class Job(SQLModel, table=True):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex, primary_key=True)
    project_id: str = Field(index=True)
    status: str = "queued"  # queued | running | succeeded | blocked | failed
    step: str = ""
    error: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    finished_at: datetime | None = None


class AuditEvent(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    project_id: str = Field(index=True)
    at: datetime = Field(default_factory=_utcnow)
    actor: str
    action: str
    detail: str = ""


def get_engine():
    global _engine
    if _engine is None:
        url = database_url()
        args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        _engine = create_engine(url, connect_args=args)
        SQLModel.metadata.create_all(_engine)
    return _engine


def reset_engine() -> None:
    """Used by tests to point at a fresh database."""
    global _engine
    _engine = None


def get_session() -> Iterator[Session]:
    with Session(get_engine()) as session:
        yield session
