"""Google Drive watcher — polls for changes and triggers ingestion of new/modified documents."""

import asyncio
import io
import logging

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from src.config import settings
from src.ingestion.coordinator import IngestionCoordinator
from src.state.ingestion_tracker import IngestionTracker
from src.state.models import IngestionEvent, SourceType

logger = logging.getLogger(__name__)

# Google Docs MIME types that need export (not direct download)
GOOGLE_DOCS_EXPORT_MAP = {
    "application/vnd.google-apps.document": ("text/plain", ".txt"),
    "application/vnd.google-apps.spreadsheet": ("text/csv", ".csv"),
    "application/vnd.google-apps.presentation": ("text/plain", ".txt"),
}

# File types we can ingest
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}
SUPPORTED_MIME_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
}


class DriveWatcher:
    """Watches Google Drive folders for new/modified documents using the Changes API.

    Uses polling (not webhooks) for simplicity — no public endpoint needed.
    Persists a page token so it can catch up on missed changes after downtime.
    """

    WATCHER_NAME = "google_drive"

    def __init__(
        self,
        coordinator: IngestionCoordinator,
        tracker: IngestionTracker,
        credentials_path: str | None = None,
        folder_ids: list[str] | None = None,
        poll_interval: int | None = None,
    ):
        self._coordinator = coordinator
        self._tracker = tracker
        self._credentials_path = credentials_path or settings.google_drive_credentials_path
        self._folder_ids = folder_ids or [
            fid.strip()
            for fid in settings.google_drive_folder_ids.split(",")
            if fid.strip()
        ]
        self._poll_interval = poll_interval or settings.google_drive_poll_interval_seconds
        self._service = None
        self._page_token = None

    def connect(self):
        """Initialize the Google Drive API service and load the page token."""
        scopes = ["https://www.googleapis.com/auth/drive.readonly"]
        credentials = service_account.Credentials.from_service_account_file(
            self._credentials_path, scopes=scopes
        )
        self._service = build("drive", "v3", credentials=credentials)

        # Load persisted page token or get an initial one
        state = self._tracker.get_watcher_state(self.WATCHER_NAME)
        self._page_token = state.get("page_token")

        if not self._page_token:
            # Get the starting page token (current state — no historical changes)
            response = self._service.changes().getStartPageToken().execute()
            self._page_token = response.get("startPageToken")
            self._save_page_token()
            logger.info(f"Drive watcher initialized with start token: {self._page_token}")
        else:
            logger.info(f"Drive watcher resuming from token: {self._page_token}")

    async def watch_loop(self):
        """Main polling loop — runs forever, checking for changes at each interval."""
        logger.info(
            f"Drive watcher started. Watching folders: {self._folder_ids}, "
            f"polling every {self._poll_interval}s"
        )

        while True:
            try:
                changes = self._poll_changes()
                for change in changes:
                    if self._is_relevant(change):
                        await self._handle_change(change)
            except Exception as e:
                logger.error(f"Drive polling error: {e}", exc_info=True)

            await asyncio.sleep(self._poll_interval)

    def _poll_changes(self) -> list[dict]:
        """Use Changes.list with the saved page token to get deltas since last poll."""
        results = []
        page_token = self._page_token

        while page_token:
            response = (
                self._service.changes()
                .list(
                    pageToken=page_token,
                    spaces="drive",
                    includeItemsFromAllDrives=False,
                    fields=(
                        "nextPageToken, newStartPageToken, "
                        "changes(fileId, removed, "
                        "file(name, mimeType, modifiedTime, md5Checksum, parents, trashed))"
                    ),
                )
                .execute()
            )

            results.extend(response.get("changes", []))

            if "newStartPageToken" in response:
                # All changes consumed — save the new start token
                self._page_token = response["newStartPageToken"]
                self._save_page_token()

            page_token = response.get("nextPageToken")

        if results:
            logger.info(f"Drive poll returned {len(results)} change(s)")

        return results

    def _is_relevant(self, change: dict) -> bool:
        """Check if the changed file is in a watched folder and is a supported type."""
        if change.get("removed"):
            return False

        file_info = change.get("file", {})
        if file_info.get("trashed"):
            return False

        # Check if file is in one of the watched folders
        parents = file_info.get("parents", [])
        if not any(fid in parents for fid in self._folder_ids):
            return False

        # Check if it's a supported file type
        mime_type = file_info.get("mimeType", "")
        filename = file_info.get("name", "")
        ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

        is_google_doc = mime_type in GOOGLE_DOCS_EXPORT_MAP
        is_supported_file = ext in SUPPORTED_EXTENSIONS or mime_type in SUPPORTED_MIME_TYPES

        return is_google_doc or is_supported_file

    async def _handle_change(self, change: dict):
        """Download the changed file and trigger ingestion."""
        file_id = change["fileId"]
        file_info = change["file"]
        filename = file_info["name"]
        mime_type = file_info.get("mimeType", "")
        md5 = file_info.get("md5Checksum", "")

        source_id = f"drive:{file_id}"

        # Check if this exact version is already ingested
        if md5 and self._tracker.is_already_ingested(source_id, md5):
            logger.debug(f"Skipping unchanged file: {filename}")
            return

        # Check if this is an update to an existing document
        existing = self._tracker.get_document(source_id)
        is_update = existing is not None

        logger.info(
            f"{'Updating' if is_update else 'New file'}: {filename} (id={file_id})"
        )

        # Download the file content
        try:
            content, actual_filename = self._download_file(file_id, mime_type, filename)
        except Exception as e:
            logger.error(f"Failed to download {filename}: {e}")
            return

        if not content:
            logger.warning(f"Empty content for {filename}, skipping")
            return

        # Create and process the ingestion event
        event = IngestionEvent(
            source_type=SourceType.DRIVE,
            source_id=source_id,
            filename=actual_filename,
            content=content,
            content_hash=md5 or str(hash(content)),
            modified_at=file_info.get("modifiedTime"),
            is_update=is_update,
            metadata={"drive_file_id": file_id, "mime_type": mime_type},
        )

        try:
            result = self._coordinator.ingest_event(event)
            logger.info(f"Ingested {actual_filename}: {result}")
        except Exception as e:
            logger.error(f"Ingestion failed for {actual_filename}: {e}")

    def _download_file(
        self, file_id: str, mime_type: str, filename: str
    ) -> tuple[bytes, str]:
        """Download a file from Drive. Exports Google Docs to plain text."""
        if mime_type in GOOGLE_DOCS_EXPORT_MAP:
            export_mime, ext = GOOGLE_DOCS_EXPORT_MAP[mime_type]
            request = self._service.files().export_media(
                fileId=file_id, mimeType=export_mime
            )
            # Replace Google Docs extension with export extension
            actual_filename = filename.rsplit(".", 1)[0] + ext if "." in filename else filename + ext
        else:
            request = self._service.files().get_media(fileId=file_id)
            actual_filename = filename

        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)

        done = False
        while not done:
            _, done = downloader.next_chunk()

        content = buffer.getvalue()
        logger.info(f"Downloaded {actual_filename}: {len(content)} bytes")
        return content, actual_filename

    def _save_page_token(self):
        """Persist the current page token for resume after restart."""
        self._tracker.save_watcher_state(
            self.WATCHER_NAME, {"page_token": self._page_token}
        )
