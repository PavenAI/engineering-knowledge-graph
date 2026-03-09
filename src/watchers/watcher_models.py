"""Shared models for source watchers (Google Drive, Slack)."""

from src.state.models import IngestionEvent, SourceType

# Re-export for convenience — watchers import from here
__all__ = ["IngestionEvent", "SourceType"]
