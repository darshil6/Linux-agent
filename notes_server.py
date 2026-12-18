from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import SamplingMessage, TextContent
from pydantic import BaseModel, Field

DB_PATH = Path(__file__).with_name("notes.db")
SESSIONS_DB_PATH = Path(__file__).with_name("sessions.db")


class ConfirmDelete(BaseModel):
    """Elicitation schema asking the user to confirm deleting a note."""

    confirm: bool = Field(description="Set true to confirm deletion, false to cancel")


@dataclass
class NotesContext:
    """Shared SQLite connection managed for the stdio server's lifespan."""

    conn: sqlite3.Connection


@asynccontextmanager
async def notes_lifespan(server: FastMCP) -> AsyncIterator[NotesContext]:
    """Open SQLite, ensure schema exists, and close cleanly on shutdown."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            tag TEXT DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            deleted_at TIMESTAMP DEFAULT NULL
        )
        """
    )
    cols = {row[1] for row in conn.execute("PRAGMA table_info(notes)").fetchall()}
    if "tag" not in cols:
        conn.execute("ALTER TABLE notes ADD COLUMN tag TEXT DEFAULT ''")
    if "deleted_at" not in cols:
        conn.execute("ALTER TABLE notes ADD COLUMN deleted_at TIMESTAMP DEFAULT NULL")
    conn.commit()
    try:
        yield NotesContext(conn=conn)
    finally:
        conn.close()


mcp = FastMCP("Local Notes MCP (stdio)", lifespan=notes_lifespan)


@mcp.tool()
async def save_note(title: str, content: str, ctx: Context) -> str:
    """Save a note to the local SQLite database."""
    conn = ctx.request_context.lifespan_context.conn
    cur = conn.execute(
        "INSERT INTO notes (title, content) VALUES (?, ?)",
        (title, content),
    )
    conn.commit()
    await ctx.info(f"Saved note #{cur.lastrowid}: {title}")
    return f"Saved note #{cur.lastrowid}: '{title}'"


@mcp.tool()
async def list_notes(ctx: Context) -> list[dict]:
    """List all active (non-deleted) notes from the local SQLite database."""
    conn = ctx.request_context.lifespan_context.conn
    rows = conn.execute(
        "SELECT id, title, content, tag, created_at FROM notes "
        "WHERE deleted_at IS NULL ORDER BY id DESC"
    ).fetchall()
    return [dict(row) for row in rows]


@mcp.tool()
async def search_notes(query: str, ctx: Context) -> list[dict]:
    """Search active saved notes by keyword in title or content."""
    conn = ctx.request_context.lifespan_context.conn
    pattern = f"%{query}%"
    rows = conn.execute(
        "SELECT id, title, content, tag, created_at FROM notes "
        "WHERE deleted_at IS NULL AND (title LIKE ? OR content LIKE ?) ORDER BY id DESC",
        (pattern, pattern),
    ).fetchall()
    return [dict(row) for row in rows]


@mcp.tool()
async def delete_note(note_id: int, ctx: Context) -> str:
    """Soft-delete a note by its ID (can be restored later with recover_note)."""
    conn = ctx.request_context.lifespan_context.conn
    cur = conn.execute(
        "UPDATE notes SET deleted_at = CURRENT_TIMESTAMP WHERE id = ? AND deleted_at IS NULL",
        (note_id,),
    )
    conn.commit()
    if cur.rowcount == 0:
        raise ValueError(f"Active note #{note_id} not found")
    await ctx.info(f"Moved note #{note_id} to trash")
    return f"Deleted note #{note_id} (recoverable via recover_note)"


@mcp.tool()
async def update_note(
    note_id: int,
    ctx: Context,
    title: str | None = None,
    content: str | None = None,
    tag: str | None = None,
) -> str:
    """Update a note's title, content, and/or tag by ID."""
    updates, values = [], []
    for col, val in (("title", title), ("content", content), ("tag", tag)):
        if val is not None:
            updates.append(f"{col} = ?")
            values.append(val)
    if not updates:
        raise ValueError("Provide at least one of title, content, or tag to update")

    conn = ctx.request_context.lifespan_context.conn
    values.append(note_id)
    cur = conn.execute(f"UPDATE notes SET {', '.join(updates)} WHERE id = ?", values)
    conn.commit()
    if cur.rowcount == 0:
        raise ValueError(f"Note #{note_id} not found")
    await ctx.info(f"Updated note #{note_id}")
    return f"Updated note #{note_id}"


@mcp.tool()
async def list_notes_by_tag(tag: str, ctx: Context) -> list[dict]:
    """List all active notes matching a given tag."""
    conn = ctx.request_context.lifespan_context.conn
    rows = conn.execute(
        "SELECT id, title, content, tag, created_at FROM notes "
        "WHERE deleted_at IS NULL AND LOWER(tag) = LOWER(?) ORDER BY id DESC",
        (tag,),
    ).fetchall()
    return [dict(row) for row in rows]


@mcp.tool()
async def safe_delete_note(note_id: int, ctx: Context) -> str:
    """Ask the user for confirmation via MCP elicitation before soft-deleting a note."""
    conn = ctx.request_context.lifespan_context.conn
    row = conn.execute(
        "SELECT id, title FROM notes WHERE id = ? AND deleted_at IS NULL",
        (note_id,),
    ).fetchone()
    if not row:
        raise ValueError(f"Active note #{note_id} not found")

    result = await ctx.elicit(
        message=f"Confirm deleting note #{note_id} ('{row['title']}')?",
        schema=ConfirmDelete,
    )
    if result.action != "accept" or not result.data or not result.data.confirm:
        return f"Cancelled deletion of note #{note_id}."

    conn.execute(
        "UPDATE notes SET deleted_at = CURRENT_TIMESTAMP WHERE id = ? AND deleted_at IS NULL",
        (note_id,),
    )
    conn.commit()
    await ctx.info(f"Confirmed and moved note #{note_id} to trash")
    return f"Deleted note #{note_id} ('{row['title']}'). You can restore it with recover_note."


@mcp.tool()
async def list_deleted_notes(ctx: Context) -> list[dict]:
    """List soft-deleted notes currently in the trash."""
    conn = ctx.request_context.lifespan_context.conn
    rows = conn.execute(
        "SELECT id, title, content, tag, deleted_at FROM notes "
        "WHERE deleted_at IS NOT NULL ORDER BY deleted_at DESC"
    ).fetchall()
    return [dict(row) for row in rows]


@mcp.tool()
async def recover_note(note_id: int, ctx: Context) -> str:
    """Recover a soft-deleted note from the trash by its ID."""
    conn = ctx.request_context.lifespan_context.conn
    cur = conn.execute(
        "UPDATE notes SET deleted_at = NULL WHERE id = ? AND deleted_at IS NOT NULL",
        (note_id,),
    )
    conn.commit()
    if cur.rowcount == 0:
        raise ValueError(f"Deleted note #{note_id} not found in trash")
    await ctx.info(f"Recovered note #{note_id}")
    return f"Recovered note #{note_id}."


@mcp.tool()
def search_chat_sessions(keyword: str) -> list[dict]:
    """Search past chat sessions in sessions.db for a keyword."""
    if not SESSIONS_DB_PATH.exists():
        return []
    with sqlite3.connect(SESSIONS_DB_PATH) as conn:
        rows = conn.execute(
            "SELECT session_id, updated_at, messages_json FROM sessions "
            "WHERE LOWER(messages_json) LIKE LOWER(?) ORDER BY updated_at DESC",
            (f"%{keyword}%",),
        ).fetchall()
    return [
        {"session_id": sid, "updated_at": updated_at, "message_count": len(json.loads(raw))}
        for sid, updated_at, raw in rows
    ]


@mcp.tool()
async def summarize_notes_ai(ctx: Context) -> str:
    """Use MCP Sampling to ask the client's LLM to summarize all saved notes."""
    conn = ctx.request_context.lifespan_context.conn
    rows = conn.execute(
        "SELECT id, title, content, tag FROM notes WHERE deleted_at IS NULL ORDER BY id DESC"
    ).fetchall()
    if not rows:
        return "There are no saved notes to summarize."

    formatted = "\n".join(
        f"- #{r['id']} [{r['tag'] or 'untagged'}] {r['title']}: {r['content']}"
        for r in rows
    )
    result = await ctx.session.create_message(
        messages=[
            SamplingMessage(
                role="user",
                content=TextContent(
                    type="text",
                    text=f"Summarize these saved notes concisely with action items:\n\n{formatted}",
                ),
            )
        ],
        max_tokens=400,
    )
    if isinstance(result.content, TextContent):
        return result.content.text
    return str(result.content)


@mcp.resource("notes://all", mime_type="application/json")
def read_all_notes() -> str:
    """Read all saved notes as a JSON resource."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        rows = conn.execute(
            "SELECT id, title, content, created_at FROM notes WHERE deleted_at IS NULL ORDER BY id DESC"
        ).fetchall()
    return json.dumps([dict(row) for row in rows], indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
