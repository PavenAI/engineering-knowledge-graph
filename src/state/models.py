"""Data models for ingestion state tracking."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    """Where a document originated from."""

    DRIVE = "drive"
    SLACK = "slack"
    UPLOAD = "upload"


class IngestionStatus(str, Enum):
    """Processing status of a document."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class IngestionEvent(BaseModel):
    """An event representing a document that needs to be ingested."""

    source_type: SourceType
    source_id: str  # Unique ID: "drive:{file_id}" or "slack:{channel}:{ts}"
    filename: str
    content: bytes
    content_hash: str  # MD5 or SHA256 of content
    modified_at: str | None = None
    is_update: bool = False  # True if replacing an existing version
    metadata: dict = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    """Tracks the ingestion state of a document in the system."""

    source_id: str
    source_type: str
    filename: str
    content_hash: str
    status: IngestionStatus
    chunk_ids: list[str] = Field(default_factory=list)
    entity_count: int = 0
    relationship_count: int = 0
    ingested_at: datetime | None = None
    updated_at: datetime | None = None
    error_message: str | None = None
    metadata: dict = Field(default_factory=dict)
