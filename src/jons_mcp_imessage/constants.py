"""Constants for My iMessage MCP server."""

import os
from pathlib import Path

# Timeouts
REQUEST_TIMEOUT: float = float(os.environ.get("REQUEST_TIMEOUT", "60.0"))
SHUTDOWN_TIMEOUT: float = 5.0

# Pagination defaults
DEFAULT_PAGINATION_LIMIT: int = 20
DEFAULT_PAGINATION_OFFSET: int = 0

# iMessage database paths
CHAT_DB_PATH: str = os.path.expanduser("~/Library/Messages/chat.db")
ATTACHMENTS_PATH: str = os.path.expanduser("~/Library/Messages/Attachments")

# Contacts database paths
CONTACTS_DB_PATH: Path = (
    Path.home() / "Library/Application Support/AddressBook/AddressBook-v22.abcddb"
)
CONTACTS_SOURCES_PATH: Path = (
    Path.home() / "Library/Application Support/AddressBook/Sources"
)

# CoreData timestamp epoch
# CoreData uses seconds since 2001-01-01 00:00:00 UTC
# This is the offset from Unix epoch (1970-01-01) to CoreData epoch
COREDATA_EPOCH: int = 978307200

# Message pagination
DEFAULT_MESSAGE_LIMIT: int = 50
