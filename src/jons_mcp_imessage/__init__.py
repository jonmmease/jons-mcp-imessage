"""My iMessage MCP server."""

from .exceptions import (
    ContactsPermissionError,
    EmbeddingError,
    SearchIndexError,
    SyncError,
)
from .server import main, mcp
from .tools import hello_world

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "main",
    "mcp",
    "hello_world",
    # Exceptions
    "ContactsPermissionError",
    "EmbeddingError",
    "SearchIndexError",
    "SyncError",
]
