import asyncio
from contextlib import AsyncExitStack
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
import uuid

import jwt
from langchain_core.messages import AIMessage, HumanMessage, messages_from_dict, messages_to_dict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.agents.middleware import (
    HostExecutionPolicy,
    HumanInTheLoopMiddleware,
    InterruptOnConfig,
    RedactionRule,
    ShellToolMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langchain_mcp_adapters.callbacks import CallbackContext, Callbacks
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.types import CreateMessageResult, ElicitResult, TextContent
from dotenv import load_dotenv

load_dotenv()

WORKSPACE_ROOT = Path(__file__).resolve().parent
NOTES_SERVER_PATH = str(Path(__file__).with_name("notes_server.py"))
SYSTEM_SERVER_PATH = str(Path(__file__).with_name("system_server.py"))
SESSIONS_DB_PATH = Path(__file__).with_name("sessions.db")


def init_sessions_db() -> None:
    """Create the SQLite table used to persist chat sessions across runs."""
    with sqlite3.connect(SESSIONS_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                messages_json TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def list_saved_sessions() -> list[tuple[str, str, int]]:
    """Return (session_id, updated_at, message_count) for all saved sessions."""
    with sqlite3.connect(SESSIONS_DB_PATH) as conn:
        rows = conn.execute(
            "SELECT session_id, updated_at, messages_json FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
    return [(sid, updated_at, len(json.loads(raw))) for sid, updated_at, raw in rows]


def load_session_messages(session_id: str) -> list:
    """Load persisted LangChain messages for a given session_id, stripping dangling tool calls."""
    with sqlite3.connect(SESSIONS_DB_PATH) as conn:
        row = conn.execute(
            "SELECT messages_json FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    if not row:
        return []
    msgs = messages_from_dict(json.loads(row[0]))
    answered_ids = {m.tool_call_id for m in msgs if getattr(m, "type", None) == "tool" and getattr(m, "tool_call_id", None)}
    cleaned: list = []
    for m in msgs:
        tcs = getattr(m, "tool_calls", None) or []
        if getattr(m, "type", None) == "ai" and tcs:
            # Drop any incomplete AI tool-call message that has no matching ToolMessage result
            if any(tc.get("id") not in answered_ids for tc in tcs):
                continue
        cleaned.append(m)
    return cleaned


def save_session_messages(session_id: str, messages: list) -> None:
    """Persist all LangChain messages for a session_id to SQLite."""
    payload = json.dumps(messages_to_dict(messages))
    with sqlite3.connect(SESSIONS_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO sessions (session_id, messages_json, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(session_id) DO UPDATE SET
                messages_json = excluded.messages_json,
                updated_at = CURRENT_TIMESTAMP
            """,
            (session_id, payload),
        )


def delete_session(session_id: str) -> bool:
    """Delete a saved chat session from SQLite."""
    with sqlite3.connect(SESSIONS_DB_PATH) as conn:
        cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        return cur.rowcount > 0


def _clean_schema_for_gemini(obj):
    """Recursively strip JSON Schema keys unsupported by Gemini tool declarations."""
    if isinstance(obj, dict):
        return {
            k: _clean_schema_for_gemini(v)
            for k, v in obj.items()
            if k not in ("$schema", "additionalProperties")
        }
    if isinstance(obj, list):
        return [_clean_schema_for_gemini(item) for item in obj]
    return obj


def _sanitize_tools_for_gemini(tools: list) -> list:
    for tool in tools:
        if isinstance(getattr(tool, "args_schema", None), dict):
            tool.args_schema = _clean_schema_for_gemini(tool.args_schema)
    return tools


def _needs_shell_approval(request) -> bool:
    """Require human approval before running privileged or destructive shell commands."""
    tool_call = getattr(request, "tool_call", request)
    cmd = str((tool_call.get("args") or {}).get("command", ""))
    return bool(re.search(r"\b(sudo|kill|pkill|killall|fuser|rm|rmdir|systemctl|chmod|chown|dd|shutdown|reboot)\b", cmd))


def _run_sudo_interactive(command: str) -> str:
    """Run an approved sudo command with the real terminal TTY for password entry."""
    print("\n[Interactive sudo] Enter your password if prompted by sudo...")
    proc = subprocess.run(
        ["bash", "-lc", command],
        cwd=WORKSPACE_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output = (proc.stdout or "").strip() or "(no output)"
    return f"[exit={proc.returncode}]\n{output}"


def _extract_text(content) -> str:
    """Extract plain text from string or structured content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(p for p in parts if p)
    return str(content)


def print_session_preview(messages: list, limit: int = 4) -> None:
    """Show the most recent messages when resuming a session."""
    recent = [m for m in messages if m.type in ("human", "ai") and _extract_text(m.content)]
    if not recent:
        return
    print(f"\nRestored {len(messages)} messages (showing last {min(limit, len(recent))}):")
    for m in recent[-limit:]:
        role = "You" if m.type == "human" else "Agent"
        print(f"  {role}: {_extract_text(m.content)}")


async def on_logging_message(params, context: CallbackContext) -> None:
    """Print log notifications emitted via ctx.info/warning/error on any server."""
    print(f"[MCP log | {context.server_name}:{context.tool_name}] {params.level}: {params.data}")


async def on_progress(
    progress: float,
    total: float | None,
    message: str | None,
    context: CallbackContext,
) -> None:
    """Print progress updates emitted via ctx.report_progress on any server."""
    total_str = f"/{total:g}" if total is not None else ""
    msg_str = f" - {message}" if message else ""
    print(f"[MCP progress | {context.server_name}:{context.tool_name}] {progress:g}{total_str}{msg_str}")


async def on_elicitation(mcp_context, params, context: CallbackContext) -> ElicitResult:
    """Prompt the user in the terminal when an MCP tool calls ctx.elicit(...)."""
    print(f"\n[MCP elicitation | {context.server_name}:{context.tool_name}] {params.message}")
    answer = input("Approve? (y/n): ").strip().lower()
    if answer in ("y", "yes"):
        return ElicitResult(action="accept", content={"confirm": True})
    return ElicitResult(action="decline")


def mint_mcp_jwt(secret: str, scopes: list[str] | None = None) -> str:
    """Mint a short-lived HS256 JWT for authenticating with mcp_server.py."""
    now = int(time.time())
    payload = {
        "sub": "local-user",
        "client_id": "my-langgraph-client",
        "iss": "https://auth.example.com",
        "aud": "http://localhost:8000/mcp",
        "iat": now,
        "exp": now + 3600,
        "scope": " ".join(scopes or ["tools:read", "tools:execute", "files:read"]),
    }
    return jwt.encode(payload, secret, algorithm="HS256")


async def main():
    jwt_secret = os.environ.get("MCP_JWT_SECRET") or os.environ["MCP_API_TOKEN"]
    auth_token = mint_mcp_jwt(jwt_secret)

    # Initialize Gemini upfront so MCP sampling can reuse it too
    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )

    async def sampling_callback(context, params):
        """Handle MCP Sampling requests (ctx.session.create_message) using Gemini."""
        lc_messages = []
        for msg in params.messages:
            text = msg.content.text if hasattr(msg.content, "text") else str(msg.content)
            lc_messages.append(
                AIMessage(content=text) if msg.role == "assistant" else HumanMessage(content=text)
            )
        reply = await model.ainvoke(lc_messages)
        return CreateMessageResult(
            role="assistant",
            content=TextContent(type="text", text=_extract_text(reply.content)),
            model="gemini-3.5-flash-lite",
            stopReason="endTurn",
        )

    # Connect to MCP servers:
    # 1) "my_mcp" over Streamable HTTP (with signed JWT Bearer auth)
    # 2) "notes" over stdio (launched as a local child process + sampling support)
    # 3) "system" over stdio (read-only system & process monitor)
    connections = {
        "my_mcp": {
            "transport": "http",
            "url": "http://localhost:8000/mcp",
            "headers": {
                "Authorization": f"Bearer {auth_token}",
            },
            "session_kwargs": {"sampling_callback": sampling_callback},
        },
        "notes": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [NOTES_SERVER_PATH],
            "session_kwargs": {"sampling_callback": sampling_callback},
        },
        "system": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [SYSTEM_SERVER_PATH],
        },
    }

    client = MultiServerMCPClient(
        connections,
        callbacks=Callbacks(
            on_logging_message=on_logging_message,
            on_progress=on_progress,
            on_elicitation=on_elicitation,
        ),
    )

    async with AsyncExitStack() as stack:
        # 1. Discover MCP tools
        tools = _sanitize_tools_for_gemini(await client.get_tools())

        print("Available MCP tools:")
        for tool in tools:
            print(f" - {tool.name}: {tool.description}")

        # 2. Read MCP resources (static + URI template)
        resources = await client.get_resources(
            "my_mcp",
            uris=["server://info", "math://constants/pi"],
        )
        print("\nMCP resources:")
        for res in resources:
            print(f" - {res.metadata.get('uri')}: {res.as_string()}")

        # 3. Fetch an MCP prompt template
        prompt_messages = await client.get_prompt(
            "my_mcp",
            "city_briefing",
            arguments={"location": "Gujarat"},
        )
        print("\nMCP prompt ('city_briefing'):")
        for msg in prompt_messages:
            print(f" - [{msg.type}] {msg.content}")

        # Set up LangGraph checkpointer + SQLite persistence + middleware + streaming agent
        init_sessions_db()
        checkpointer = InMemorySaver()
        middleware = [
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "shell": InterruptOnConfig(
                        allowed_decisions=["approve", "reject", "respond"],
                        description="Privileged or destructive shell command requires human approval",
                        when=_needs_shell_approval,
                    )
                },
            ),
            ShellToolMiddleware(
                workspace_root=WORKSPACE_ROOT,
                execution_policy=HostExecutionPolicy(
                    command_timeout=15.0,
                    max_output_lines=80,
                ),
                redaction_rules=[
                    RedactionRule(
                        pii_type="api_key",
                        strategy="redact",
                        detector=r"(?:AIza|AQ\.)[A-Za-z0-9._-]+",
                    )
                ],
            ),
            ToolCallLimitMiddleware(run_limit=100),
            SummarizationMiddleware(
                model=model,
                trigger=("messages", 20),
                keep=("messages", 10),
            ),
        ]
        agent = create_agent(
            model=model,
            tools=tools,
            middleware=middleware,
            system_prompt=(
                "You are a helpful assistant with access to local MCP tools for math, weather, "
                "workspace files, web search, country/currency lookups, persistent SQLite notes, "
                "port diagnostics, cron management, systemd services/logs, disk cleanup, "
                "system/process monitoring, and a workspace shell tool. "
                "Always prefer diagnose_port and list_listening_ports over raw ss/lsof/netstat in shell, "
                "use list_scheduled_jobs, add_cron_job, and remove_cron_job instead of editing crontab via bash, "
                "use get_service_status, get_service_logs, and manage_service instead of raw systemctl or "
                "journalctl commands in shell, use find_large_files instead of raw find ... -size in shell, "
                "use list_git_repos, git_repo_status, git_diff_summary, and git_safe_commit instead of raw git "
                "commands in shell, "
                "and always run clean_safe_caches(dry_run=True) first to preview space savings before running "
                "with dry_run=False. Rely on tool results already in conversation history instead of "
                "re-running earlier turns' commands, and answer concisely."
            ),
            checkpointer=checkpointer,
        )

        saved = list_saved_sessions()
        if saved:
            print("\nSaved sessions:")
            for sid, updated_at, count in saved:
                print(f" - {sid} ({count} messages, updated {updated_at})")

        chosen = input("\nEnter session ID to resume (or press Enter for new session): ").strip()
        session_id = chosen or f"session-{uuid.uuid4().hex[:6]}"
        seeded_threads: set[str] = set()

        prior = load_session_messages(session_id)
        if prior:
            print(f"Resumed session '{session_id}'.")
            print_session_preview(prior)
        else:
            print(f"Started new session '{session_id}'.")

        print("\nCommands: 'exit'/'quit' to stop, '/sessions' to list, '/use <id>' to switch, '/history' to view.")

        while True:
            user_input = input(f"\n[{session_id}] You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                print("Goodbye!")
                break
            if user_input == "/sessions":
                for sid, updated_at, count in list_saved_sessions():
                    print(f" - {sid} ({count} messages, updated {updated_at})")
                continue
            if user_input == "/history":
                print_session_preview(load_session_messages(session_id), limit=20)
                continue
            if user_input.startswith("/use "):
                new_id = user_input[5:].strip()
                if not new_id:
                    print("Usage: /use <session_id>")
                    continue
                session_id = new_id
                prior = load_session_messages(session_id)
                if prior:
                    print(f"Switched to existing session '{session_id}'.")
                    print_session_preview(prior)
                else:
                    print(f"Switched to new session '{session_id}'.")
                continue

            turn_messages: list = []
            if session_id not in seeded_threads:
                prior = load_session_messages(session_id)
                if prior:
                    turn_messages.extend(prior)
                seeded_threads.add(session_id)
            turn_messages.append({"role": "user", "content": user_input})

            print("\nAgent: ", end="", flush=True)
            streamed_any = False
            seen_tool_calls: set[str] = set()
            seen_tool_results: set[str] = set()
            pending_payload: dict | Command = {"messages": turn_messages}
            config = {"configurable": {"thread_id": session_id}}

            while True:
                async for mode, chunk in agent.astream(
                    pending_payload,
                    config=config,
                    stream_mode=["messages", "updates"],
                ):
                    if mode == "messages":
                        msg_chunk, _meta = chunk
                        if getattr(msg_chunk, "type", None) in ("AIMessageChunk", "ai"):
                            text_part = _extract_text(msg_chunk.content)
                            if text_part:
                                print(text_part, end="", flush=True)
                                streamed_any = True
                    elif mode == "updates":
                        for node_name, update in chunk.items():
                            if node_name not in ("model", "tools"):
                                continue
                            if not isinstance(update, dict) or "messages" not in update:
                                continue
                            msgs_update = update["messages"]
                            if not isinstance(msgs_update, list):
                                continue
                            for msg in msgs_update:
                                if node_name == "model":
                                    for tc in getattr(msg, "tool_calls", None) or []:
                                        tc_id = tc.get("id") or f"{tc.get('name')}:{tc.get('args')}"
                                        if tc_id not in seen_tool_calls:
                                            seen_tool_calls.add(tc_id)
                                            print(f"\n[Tool call] {tc['name']}({tc['args']})", flush=True)
                                elif node_name == "tools" and getattr(msg, "type", None) == "tool":
                                    res_id = getattr(msg, "tool_call_id", None) or getattr(msg, "id", None)
                                    if res_id not in seen_tool_results:
                                        if res_id is not None:
                                            seen_tool_results.add(res_id)
                                        preview = _extract_text(msg.content).replace("\n", " ")[:120]
                                        print(f"[Tool result | {msg.name}] {preview}", flush=True)

                state = await agent.aget_state(config=config)
                if not state.interrupts:
                    break

                decisions = []
                for intr in state.interrupts:
                    for req in intr.value.get("action_requests", []):
                        cmd = str((req.get("args") or {}).get("command", ""))
                        print(f"\n[Approval required | {req.get('name')}] {cmd}")
                        ans = input("Approve execution? (y/n): ").strip().lower()
                        if ans not in ("y", "yes"):
                            decisions.append({"type": "reject", "message": "User rejected this command."})
                        elif re.search(r"\bsudo\b", cmd):
                            result_text = _run_sudo_interactive(cmd)
                            decisions.append({"type": "respond", "message": result_text})
                        else:
                            decisions.append({"type": "approve"})

                pending_payload = Command(resume={"decisions": decisions})
                print("\nAgent: ", end="", flush=True)

            final_msgs = state.values.get("messages", [])
            if not streamed_any and final_msgs:
                print(_extract_text(final_msgs[-1].content), end="")

            print()
            if final_msgs:
                save_session_messages(session_id, final_msgs)


if __name__ == "__main__":
    asyncio.run(main())
