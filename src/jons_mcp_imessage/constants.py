"""Constants for My iMessage MCP server."""

import os

# Timeouts
REQUEST_TIMEOUT: float = float(os.environ.get("REQUEST_TIMEOUT", "60.0"))
SHUTDOWN_TIMEOUT: float = 5.0

# Pagination defaults
DEFAULT_PAGINATION_LIMIT: int = 20
DEFAULT_PAGINATION_OFFSET: int = 0

# iMessage database paths
CHAT_DB_PATH: str = os.path.expanduser("~/Library/Messages/chat.db")
ATTACHMENTS_PATH: str = os.path.expanduser("~/Library/Messages/Attachments")

# CoreData timestamp epoch
# CoreData uses seconds since 2001-01-01 00:00:00 UTC
# This is the offset from Unix epoch (1970-01-01) to CoreData epoch
COREDATA_EPOCH: int = 978307200

# Message pagination
DEFAULT_MESSAGE_LIMIT: int = 50
