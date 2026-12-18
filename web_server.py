"""Local Web UI & WebSocket server for the Linux MCP Agent (127.0.0.1:8500)."""

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import uuid

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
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
from langchain_mcp_adapters.callbacks import CallbackContext, Callbacks
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp.types import CreateMessageResult, ElicitResult, TextContent
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect
import uvicorn

import agent as agent_core

load_dotenv(Path(__file__).with_name(".env"))

WEB_HOST = "127.0.0.1"
WEB_PORT = 8500
STATIC_DIR = Path(__file__).with_name("static")
MCP_SERVER_PATH = Path(__file__).with_name("mcp_server.py")


def _is_port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


async def _ensure_mcp_server_running() -> subprocess.Popen | None:
    """Start mcp_server.py on 127.0.0.1:8000 if it is not already listening."""
    if _is_port_open("127.0.0.1", 8000):
        return None
    proc = subprocess.Popen(
        [sys.executable, str(MCP_SERVER_PATH)],
        cwd=str(agent_core.WORKSPACE_ROOT),
    )
    for _ in range(50):
        if _is_port_open("127.0.0.1", 8000):
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"mcp_server.py exited early with code {proc.returncode}")
        await asyncio.sleep(0.2)
    raise RuntimeError("Timed out waiting for mcp_server.py on port 8000")


async def _run_sudo_with_password(command: str, password: str) -> str:
    """Execute a sudo command using stdin (-S) without logging or storing the password."""
    # Replace leading `sudo ` with `sudo -S -p "" ` so password is read cleanly from stdin
    rewritten = re.sub(r"^\s*sudo\s+", 'sudo -S -p "" ', command.strip(), count=1)
    if rewritten == command.strip():
        rewritten = re.sub(r"\bsudo\s+", 'sudo -S -p "" ', command.strip())

    proc = await asyncio.create_subprocess_exec(
        "bash",
        "-lc",
        rewritten,
        cwd=str(agent_core.WORKSPACE_ROOT),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    stdout_bytes, _ = await proc.communicate(input=f"{password}\n".encode("utf-8"))
    output = stdout_bytes.decode("utf-8", errors="replace").strip() or "(no output)"
    return f"[exit={proc.returncode}]\n{output}"


class WebAgentRuntime:
    """Holds the shared MCP client, LangGraph agent, and active WebSocket callbacks."""

    def __init__(self) -> None:
        self.mcp_proc: subprocess.Popen | None = None
        self.agent = None
        self.checkpointer = InMemorySaver()
        self.seeded_threads: set[str] = set()
        self.session_locks: dict[str, asyncio.Lock] = {}
        self.active_ws: WebSocket | None = None
        self.pending_elicitations: dict[str, asyncio.Future] = {}

    async def startup(self) -> None:
        agent_core.init_sessions_db()
        self.mcp_proc = await _ensure_mcp_server_running()

        jwt_secret = os.environ.get("MCP_JWT_SECRET") or os.environ["MCP_API_TOKEN"]
        auth_token = agent_core.mint_mcp_jwt(jwt_secret)
        model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

        async def sampling_callback(_context, params):
            lc_messages = []
            for msg in params.messages:
                text = msg.content.text if hasattr(msg.content, "text") else str(msg.content)
                lc_messages.append(
                    AIMessage(content=text) if msg.role == "assistant" else HumanMessage(content=text)
                )
            reply = await model.ainvoke(lc_messages)
            return CreateMessageResult(
                role="assistant",
                content=TextContent(type="text", text=agent_core._extract_text(reply.content)),
                model="gemini-3.5-flash-lite",
                stopReason="endTurn",
            )

        async def on_logging_message(params, context: CallbackContext) -> None:
            if self.active_ws:
                await self.active_ws.send_json(
                    {
                        "type": "mcp_log",
                        "server": context.server_name,
                        "tool": context.tool_name,
                        "level": str(params.level),
                        "message": str(params.data),
                    }
                )

        async def on_elicitation(_mcp_ctx, params, context: CallbackContext) -> ElicitResult:
            if not self.active_ws:
                return ElicitResult(action="decline")
            req_id = uuid.uuid4().hex[:10]
            fut: asyncio.Future = asyncio.get_running_loop().create_future()
            self.pending_elicitations[req_id] = fut
            await self.active_ws.send_json(
                {
                    "type": "elicitation_request",
                    "request_id": req_id,
                    "server": context.server_name,
                    "tool": context.tool_name,
                    "message": params.message,
                }
            )
            try:
                approved = await asyncio.wait_for(fut, timeout=300.0)
            except asyncio.TimeoutError:
                approved = False
            finally:
                self.pending_elicitations.pop(req_id, None)

            if approved:
                return ElicitResult(action="accept", content={"confirm": True})
            return ElicitResult(action="decline")

        client = MultiServerMCPClient(
            {
                "my_mcp": {
                    "transport": "http",
                    "url": "http://127.0.0.1:8000/mcp",
                    "headers": {"Authorization": f"Bearer {auth_token}"},
                    "session_kwargs": {"sampling_callback": sampling_callback},
                },
                "notes": {
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": [agent_core.NOTES_SERVER_PATH],
                    "session_kwargs": {"sampling_callback": sampling_callback},
                },
                "system": {
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": [agent_core.SYSTEM_SERVER_PATH],
                },
            },
            callbacks=Callbacks(
                on_logging_message=on_logging_message,
                on_elicitation=on_elicitation,
            ),
        )

        tools = agent_core._sanitize_tools_for_gemini(await client.get_tools())
        middleware = [
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "shell": InterruptOnConfig(
                        allowed_decisions=["approve", "reject", "respond"],
                        description="Privileged or destructive shell command requires human approval",
                        when=agent_core._needs_shell_approval,
                    )
                },
            ),
            ShellToolMiddleware(
                workspace_root=agent_core.WORKSPACE_ROOT,
                execution_policy=HostExecutionPolicy(command_timeout=15.0, max_output_lines=80),
                redaction_rules=[
                    RedactionRule(
                        pii_type="api_key",
                        strategy="redact",
                        detector=r"(?:AIza|AQ\.)[A-Za-z0-9._-]+",
                    )
                ],
            ),
            ToolCallLimitMiddleware(run_limit=100),
            SummarizationMiddleware(model=model, trigger=("messages", 20), keep=("messages", 10)),
        ]
        self.agent = create_agent(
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
            checkpointer=self.checkpointer,
        )

    def shutdown(self) -> None:
        if self.mcp_proc and self.mcp_proc.poll() is None:
            self.mcp_proc.terminate()
            try:
                self.mcp_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.mcp_proc.kill()


runtime = WebAgentRuntime()


@asynccontextmanager
async def lifespan(_app: Starlette):
    await runtime.startup()
    try:
        yield
    finally:
        runtime.shutdown()


async def index(_request):
    return FileResponse(STATIC_DIR / "index.html")


def _visible_messages(session_id: str) -> list[dict]:
    """Return only visible user/assistant text messages for a session."""
    formatted = []
    for m in agent_core.load_session_messages(session_id):
        if m.type in ("human", "ai"):
            txt = agent_core._extract_text(m.content)
            if txt:
                formatted.append({"role": "user" if m.type == "human" else "assistant", "text": txt})
    return formatted


def _session_title(visible_msgs: list[dict]) -> str:
    """Derive a short display title from the first user message."""
    for m in visible_msgs:
        if m["role"] == "user":
            text = " ".join(m["text"].split())
            if text:
                return text[:42] + ("..." if len(text) > 42 else "")
    return "New Chat"


async def api_list_sessions(_request):
    rows = agent_core.list_saved_sessions()
    sessions = []
    for sid, updated_at, _raw_count in rows:
        visible = _visible_messages(sid)
        sessions.append(
            {
                "session_id": sid,
                "title": _session_title(visible),
                "updated_at": updated_at,
                "message_count": len(visible),
            }
        )
    return JSONResponse({"sessions": sessions})


async def api_create_session(_request):
    sid = f"session-{uuid.uuid4().hex[:6]}"
    return JSONResponse({"session_id": sid, "title": "New Chat"})


async def api_get_session(request):
    sid = request.path_params["session_id"]
    visible = _visible_messages(sid)
    return JSONResponse({"session_id": sid, "title": _session_title(visible), "messages": visible})


async def api_delete_session(request):
    sid = request.path_params["session_id"]
    deleted = agent_core.delete_session(sid)
    runtime.seeded_threads.discard(sid)
    runtime.session_locks.pop(sid, None)
    return JSONResponse({"ok": True, "deleted": deleted, "session_id": sid})


async def ws_chat(websocket: WebSocket):
    await websocket.accept()
    session_id = websocket.path_params["session_id"]
    lock = runtime.session_locks.setdefault(session_id, asyncio.Lock())
    pending_approvals: dict[str, asyncio.Future] = {}
    agent_task: asyncio.Task | None = None

    async def run_turn(user_text: str):
        async with lock:
            runtime.active_ws = websocket
            turn_messages: list = []
            if session_id not in runtime.seeded_threads:
                prior = agent_core.load_session_messages(session_id)
                if prior:
                    turn_messages.extend(prior)
                runtime.seeded_threads.add(session_id)
            turn_messages.append({"role": "user", "content": user_text})

            seen_tool_calls: set[str] = set()
            seen_tool_results: set[str] = set()
            pending_payload: dict | Command = {"messages": turn_messages}
            config = {"configurable": {"thread_id": session_id}}
            final_text_parts: list[str] = []

            try:
                while True:
                    async for mode, chunk in runtime.agent.astream(
                        pending_payload,
                        config=config,
                        stream_mode=["messages", "updates"],
                    ):
                        if mode == "messages":
                            msg_chunk, _meta = chunk
                            if getattr(msg_chunk, "type", None) in ("AIMessageChunk", "ai"):
                                text_part = agent_core._extract_text(msg_chunk.content)
                                if text_part:
                                    final_text_parts.append(text_part)
                                    await websocket.send_json({"type": "token", "text": text_part})
                        elif mode == "updates":
                            for node_name, update in chunk.items():
                                if node_name not in ("model", "tools"):
                                    continue
                                if not isinstance(update, dict) or "messages" not in update:
                                    continue
                                msgs_upd = update["messages"]
                                if not isinstance(msgs_upd, list):
                                    continue
                                for msg in msgs_upd:
                                    if node_name == "model":
                                        for tc in getattr(msg, "tool_calls", None) or []:
                                            tc_id = tc.get("id") or f"{tc.get('name')}:{tc.get('args')}"
                                            if tc_id not in seen_tool_calls:
                                                seen_tool_calls.add(tc_id)
                                                await websocket.send_json(
                                                    {
                                                        "type": "tool_call",
                                                        "id": tc_id,
                                                        "name": tc["name"],
                                                        "args": tc.get("args", {}),
                                                    }
                                                )
                                    elif node_name == "tools" and getattr(msg, "type", None) == "tool":
                                        res_id = getattr(msg, "tool_call_id", None) or getattr(msg, "id", None)
                                        if res_id not in seen_tool_results:
                                            if res_id is not None:
                                                seen_tool_results.add(res_id)
                                            await websocket.send_json(
                                                {
                                                    "type": "tool_result",
                                                    "id": res_id,
                                                    "name": msg.name,
                                                    "output": agent_core._extract_text(msg.content),
                                                }
                                            )

                    state = await runtime.agent.aget_state(config=config)
                    if not state.interrupts:
                        break

                    decisions = []
                    for intr in state.interrupts:
                        for req in intr.value.get("action_requests", []):
                            cmd = str((req.get("args") or {}).get("command", ""))
                            needs_pw = bool(re.search(r"\bsudo\b", cmd))
                            req_id = uuid.uuid4().hex[:10]
                            fut: asyncio.Future = asyncio.get_running_loop().create_future()
                            pending_approvals[req_id] = fut
                            await websocket.send_json(
                                {
                                    "type": "approval_request",
                                    "request_id": req_id,
                                    "tool": req.get("name", "shell"),
                                    "command": cmd,
                                    "needs_password": needs_pw,
                                }
                            )
                            decision_data = await fut
                            pending_approvals.pop(req_id, None)

                            if not decision_data.get("approved"):
                                decisions.append({"type": "reject", "message": "User rejected this command."})
                            elif needs_pw:
                                pw = decision_data.get("password", "")
                                result_text = await _run_sudo_with_password(cmd, pw)
                                pw = ""
                                decisions.append({"type": "respond", "message": result_text})
                            else:
                                decisions.append({"type": "approve"})

                    pending_payload = Command(resume={"decisions": decisions})

                final_msgs = state.values.get("messages", [])
                if final_msgs:
                    agent_core.save_session_messages(session_id, final_msgs)
                    full_text = "".join(final_text_parts) or agent_core._extract_text(final_msgs[-1].content)
                else:
                    full_text = "".join(final_text_parts)
                await websocket.send_json({"type": "done", "text": full_text})
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})

    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            msg_type = data.get("type")

            if msg_type == "user_message":
                content = str(data.get("content", "")).strip()
                if content and (agent_task is None or agent_task.done()):
                    agent_task = asyncio.create_task(run_turn(content))
            elif msg_type == "approval_response":
                req_id = data.get("request_id")
                fut = pending_approvals.get(req_id)
                if fut and not fut.done():
                    fut.set_result(
                        {
                            "approved": bool(data.get("approved")),
                            "password": data.get("password", ""),
                        }
                    )
            elif msg_type == "elicitation_response":
                req_id = data.get("request_id")
                fut = runtime.pending_elicitations.get(req_id)
                if fut and not fut.done():
                    fut.set_result(bool(data.get("approved")))
    except WebSocketDisconnect:
        for fut in pending_approvals.values():
            if not fut.done():
                fut.set_result({"approved": False, "password": ""})
        if runtime.active_ws is websocket:
            runtime.active_ws = None


app = Starlette(
    lifespan=lifespan,
    middleware=[
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ],
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/api/sessions", api_list_sessions, methods=["GET"]),
        Route("/api/sessions", api_create_session, methods=["POST"]),
        Route("/api/sessions/{session_id}", api_get_session, methods=["GET"]),
        Route("/api/sessions/{session_id}", api_delete_session, methods=["DELETE"]),
        WebSocketRoute("/ws/{session_id}", ws_chat),
    ],
)


if __name__ == "__main__":
    uvicorn.run(app, host=WEB_HOST, port=WEB_PORT)
