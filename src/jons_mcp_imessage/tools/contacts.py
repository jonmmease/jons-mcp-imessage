"""Contact/handle search tools for iMessage."""

from typing import Optional

from ..db import get_connection, normalize_handle
from ..constants import DEFAULT_PAGINATION_LIMIT


async def search_contacts(
    query: str,
    limit: int = DEFAULT_PAGINATION_LIMIT,
) -> dict:
    """Search for contacts/handles in the iMessage database.

    Searches by phone number or email address. Returns matching handles
    with their service type and conversation count.

    Args:
        query: Search query (phone number or email, partial matches supported)
        limit: Maximum number of results to return (default: 20)

    Returns:
        Dictionary containing:
        - results: List of matching handles with id, service, conversation_count
        - total: Total number of matches
        - query: The normalized search query
    """
    normalized = normalize_handle(query)

    with get_connection() as conn:
        # Search for handles matching the query
        # Use LIKE for partial matching
        cursor = conn.execute(
            """
            SELECT
                h.ROWID as rowid,
                h.id,
                h.service,
                h.country,
                COUNT(DISTINCT chj.chat_id) as conversation_count
            FROM handle h
            LEFT JOIN chat_handle_join chj ON h.ROWID = chj.handle_id
            WHERE h.id LIKE ?
            GROUP BY h.ROWID
            ORDER BY conversation_count DESC
            LIMIT ?
            """,
            (f"%{normalized}%", limit),
        )

        results = []
        for row in cursor:
            results.append(
                {
                    "id": row["id"],
                    "service": row["service"],
                    "country": row["country"],
                    "conversation_count": row["conversation_count"],
                }
            )

        # Get total count
        count_cursor = conn.execute(
            "SELECT COUNT(*) FROM handle WHERE id LIKE ?",
            (f"%{normalized}%",),
        )
        total = count_cursor.fetchone()[0]

    return {
        "results": results,
        "total": total,
        "query": normalized,
    }
