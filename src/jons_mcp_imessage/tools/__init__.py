"""MCP tools for iMessage server."""

from .example import hello_world
from .health import check_permissions
from .contacts import search_contacts, lookup_contact
from .conversations import list_conversations, get_conversation_messages
from .messages import get_recent_messages, get_message_context, search_messages
from .send import send_message
from .search_index import (
    search_index_status,
    rebuild_search_index,
    get_rebuild_progress,
)

__all__ = [
    "hello_world",
    "check_permissions",
    "search_contacts",
    "lookup_contact",
    "list_conversations",
    "get_conversation_messages",
    "get_recent_messages",
    "get_message_context",
    "search_messages",
    "send_message",
    "search_index_status",
    "rebuild_search_index",
    "get_rebuild_progress",
]
