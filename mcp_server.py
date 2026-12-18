import ast
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fnmatch
import html
import operator
import os
from pathlib import Path
import pwd
import re
import shutil
import subprocess
import time
import hmac
import math
import json
from urllib.parse import parse_qs, unquote, urlparse
import httpx
import jwt
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings

load_dotenv()

JWT_SECRET = os.environ.get("MCP_JWT_SECRET") or os.environ["MCP_API_TOKEN"]
JWT_ISSUER = "https://auth.example.com"
JWT_AUDIENCE = "http://localhost:8000/mcp"


class JwtTokenVerifier(TokenVerifier):
    """Verify HS256 JWTs and extract client_id, scopes, and expiration."""

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            claims = jwt.decode(
                token,
                JWT_SECRET,
                algorithms=["HS256"],
                audience=JWT_AUDIENCE,
                issuer=JWT_ISSUER,
            )
        except jwt.PyJWTError:
            return None

        raw_scope = claims.get("scope", "")
        scopes = raw_scope.split() if isinstance(raw_scope, str) else list(raw_scope)
        return AccessToken(
            token=token,
            client_id=claims.get("client_id") or claims.get("sub", "unknown"),
            scopes=scopes,
            expires_at=claims.get("exp"),
            resource=JWT_AUDIENCE,
            subject=claims.get("sub"),
            claims=claims,
        )


def _require_scope(required_scope: str) -> None:
    """Enforce per-tool scope authorization from the verified AccessToken."""
    token = get_access_token()
    if token is None or required_scope not in token.scopes:
        raise PermissionError(f"Missing required scope '{required_scope}'")


verifier = JwtTokenVerifier()


@dataclass
class AppContext:
    """Shared resources initialized once for the MCP server's lifespan."""

    http: httpx.AsyncClient


@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
    """Create and cleanly close the shared HTTP client on server start/stop."""
    async with httpx.AsyncClient(timeout=10.0) as http:
        yield AppContext(http=http)


mcp = FastMCP(
    "Protected Local MCP",
    lifespan=app_lifespan,
    token_verifier=verifier,
    auth=AuthSettings(
        issuer_url=JWT_ISSUER,
        resource_server_url=JWT_AUDIENCE,
        required_scopes=["tools:execute"],
        validate_token_resource=True,
    ),
)


class WeatherReport(BaseModel):
    """Structured weather summary returned by get_weather."""

    location: str = Field(description="Resolved place name and country")
    latitude: float
    longitude: float
    temperature_c: float = Field(description="Current temperature in Celsius")
    wind_speed_kmh: float = Field(description="Current wind speed in km/h")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


@mcp.tool()
def hello(name: str) -> str:
    """Return a greeting."""
    return f"Hello, {name}!"


@mcp.tool()
async def get_weather(location: str, ctx: Context) -> WeatherReport:
    """Fetch current weather for a city or region using Open-Meteo."""
    await ctx.info(f"Looking up coordinates for '{location}'")
    await ctx.report_progress(progress=1, total=2, message="Geocoding location")

    http = ctx.request_context.lifespan_context.http
    geo_resp = await http.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": location, "count": 1, "language": "en"},
    )
    geo_resp.raise_for_status()
    results = geo_resp.json().get("results")
    if not results:
        raise ValueError(f"No location found matching '{location}'")

    place = results[0]
    lat, lon = place["latitude"], place["longitude"]
    resolved_name = ", ".join(
        part for part in (place.get("name"), place.get("country")) if part
    )

    await ctx.info(f"Fetching forecast for {resolved_name} ({lat}, {lon})")
    await ctx.report_progress(progress=2, total=2, message="Fetching forecast")

    weather_resp = await http.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,wind_speed_10m",
        },
    )
    weather_resp.raise_for_status()
    current = weather_resp.json()["current"]

    return WeatherReport(
        location=resolved_name,
        latitude=lat,
        longitude=lon,
        temperature_c=current["temperature_2m"],
        wind_speed_kmh=current["wind_speed_10m"],
    )


WORKSPACE_ROOT = Path(__file__).resolve().parent
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


@mcp.tool()
def calculate_expression(expression: str) -> float:
    """Safely evaluate a basic arithmetic expression (e.g. '(20 + 60) * 1.5')."""
    tree = ast.parse(expression, mode="eval")
    return _eval_ast(tree.body)


@mcp.tool()
def search_workspace_files(pattern: str = "*.py", max_results: int = 20) -> list[str]:
    """List workspace files matching a glob pattern (excluding venv and hidden files)."""
    matches = []
    for path in sorted(WORKSPACE_ROOT.rglob(pattern)):
        rel = path.relative_to(WORKSPACE_ROOT)
        if any(part.startswith(".") or part == "venv" or part == "__pycache__" for part in rel.parts):
            continue
        if path.is_file():
            matches.append(str(rel))
            if len(matches) >= max_results:
                break
    return matches


@mcp.tool()
def read_workspace_file(relative_path: str, max_lines: int = 80) -> str:
    """Safely read a non-secret text file inside the MCP workspace (requires 'files:read' scope)."""
    _require_scope("files:read")
    target = (WORKSPACE_ROOT / relative_path).resolve()
    if not target.is_relative_to(WORKSPACE_ROOT) or not target.is_file():
        raise ValueError(f"File not found inside workspace: '{relative_path}'")
    if target.name.startswith(".env") or "venv" in target.relative_to(WORKSPACE_ROOT).parts:
        raise ValueError(f"Access to '{relative_path}' is restricted")
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[:max_lines])


@mcp.tool()
def whoami() -> dict:
    """Return the authenticated caller's client_id, subject, and JWT scopes."""
    token = get_access_token()
    if token is None:
        return {"authenticated": False}
    return {
        "authenticated": True,
        "client_id": token.client_id,
        "subject": token.subject,
        "scopes": token.scopes,
    }


_IGNORED_SEARCH_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv"}


def _permission_denied_payload(target: Path) -> dict:
    return {
        "ok": False,
        "error": f"Permission denied accessing '{target}'",
        "suggestion": "If this is a protected system file requiring root privileges, run a sudo command via the shell tool.",
    }


@mcp.tool()
def read_file_lines(path: str, start_line: int = 1, end_line: int = 200) -> dict:
    """Read a specific line range from a file with line numbers included."""
    target = Path(path).expanduser().resolve()
    if target.name.startswith(".env"):
        return {"ok": False, "error": f"Access to '{target.name}' is restricted"}
    if not target.exists() or not target.is_file():
        return {"ok": False, "error": f"File not found: '{target}'"}

    start = max(1, start_line)
    end = max(start, end_line)
    try:
        all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except PermissionError:
        return _permission_denied_payload(target)

    sliced = [
        {"line": idx, "text": all_lines[idx - 1]}
        for idx in range(start, min(end, len(all_lines)) + 1)
    ]
    return {
        "ok": True,
        "path": str(target),
        "start_line": start,
        "end_line": min(end, len(all_lines)),
        "total_lines": len(all_lines),
        "lines": sliced,
    }


@mcp.tool()
def patch_file(path: str, target_text: str, replacement_text: str) -> dict:
    """Replace an exact unique text block in a file after creating a .bak backup."""
    target = Path(path).expanduser().resolve()
    if target.name.startswith(".env"):
        return {"ok": False, "error": f"Modifying '{target.name}' is restricted"}
    if not target.exists() or not target.is_file():
        return {"ok": False, "error": f"File not found: '{target}'"}
    if not target_text:
        return {"ok": False, "error": "target_text must be non-empty"}

    try:
        content = target.read_text(encoding="utf-8")
        count = content.count(target_text)
        if count == 0:
            return {"ok": False, "error": "target_text was not found in the file"}
        if count > 1:
            return {
                "ok": False,
                "error": f"target_text matched {count} locations; provide more context for a unique match",
            }

        backup_path = Path(f"{target}.bak")
        shutil.copy2(target, backup_path)
        target.write_text(content.replace(target_text, replacement_text, 1), encoding="utf-8")
        return {
            "ok": True,
            "path": str(target),
            "backup_path": str(backup_path),
            "replaced": 1,
        }
    except PermissionError:
        return _permission_denied_payload(target)


@mcp.tool()
def search_in_files(directory: str, query: str, max_results: int = 20) -> dict:
    """Recursively search for a string or regex pattern across files in a directory."""
    root = Path(directory).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        return {"ok": False, "error": f"Directory not found: '{root}'"}

    try:
        pattern = re.compile(query)
    except re.error:
        pattern = re.compile(re.escape(query))

    limit = max(1, min(max_results, 200))
    matches: list[dict] = []
    permission_errors = 0

    try:
        os.listdir(root)
    except PermissionError:
        return _permission_denied_payload(root)

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_SEARCH_DIRS)
        for fname in sorted(filenames):
            if fname.startswith(".env"):
                continue
            fpath = Path(dirpath) / fname
            try:
                with fpath.open("r", encoding="utf-8", errors="replace") as fh:
                    for line_no, line in enumerate(fh, 1):
                        if pattern.search(line):
                            matches.append(
                                {
                                    "file": str(fpath),
                                    "line": line_no,
                                    "text": line.rstrip("\r\n"),
                                }
                            )
                            if len(matches) >= limit:
                                return {
                                    "ok": True,
                                    "directory": str(root),
                                    "query": query,
                                    "count": len(matches),
                                    "truncated": True,
                                    "permission_errors": permission_errors,
                                    "matches": matches,
                                }
            except PermissionError:
                permission_errors += 1
            except OSError:
                continue

    return {
        "ok": True,
        "directory": str(root),
        "query": query,
        "count": len(matches),
        "truncated": False,
        "permission_errors": permission_errors,
        "matches": matches,
    }


class CountryInfo(BaseModel):
    """Structured country summary returned by get_country_info."""

    name: str
    capital: str
    region: str
    population: int
    currencies: list[str]


class ExchangeRate(BaseModel):
    """Structured currency conversion rate returned by get_exchange_rate."""

    base: str
    target: str
    rate: float
    last_updated_utc: str


@mcp.tool()
async def get_country_info(country: str, ctx: Context) -> CountryInfo:
    """Fetch country metadata (capital, region, population, currencies) via REST Countries."""
    http = ctx.request_context.lifespan_context.http
    resp = await http.get(f"https://restcountries.com/v3.1/name/{country}")
    if resp.status_code == 404:
        raise ValueError(f"No country found matching '{country}'")
    resp.raise_for_status()
    entry = resp.json()[0]
    currencies = [
        f"{code} ({info.get('name', code)})"
        for code, info in (entry.get("currencies") or {}).items()
    ]
    return CountryInfo(
        name=entry["name"]["common"],
        capital=(entry.get("capital") or ["N/A"])[0],
        region=entry.get("region", "Unknown"),
        population=int(entry.get("population", 0)),
        currencies=currencies,
    )


@mcp.tool()
async def get_exchange_rate(base: str = "USD", target: str = "INR", ctx: Context = None) -> ExchangeRate:
    """Fetch live exchange rate between two ISO currency codes (e.g. USD -> INR)."""
    base_code = base.upper().strip()
    target_code = target.upper().strip()
    http = ctx.request_context.lifespan_context.http
    resp = await http.get(f"https://open.er-api.com/v6/latest/{base_code}")
    resp.raise_for_status()
    data = resp.json()
    rates = data.get("rates") or {}
    if target_code not in rates:
        raise ValueError(f"Unknown target currency '{target_code}' for base '{base_code}'")
    return ExchangeRate(
        base=base_code,
        target=target_code,
        rate=float(rates[target_code]),
        last_updated_utc=data.get("time_last_update_utc", ""),
    )


@mcp.tool()
async def inspect_server_and_constant(constant_name: str = "pi", ctx: Context = None) -> dict:
    """Demonstrate a tool reading internal MCP resources via ctx.read_resource."""
    info_items = list(await ctx.read_resource("server://info"))
    const_items = list(await ctx.read_resource(f"math://constants/{constant_name}"))
    return {
        "server_info": json.loads(info_items[0].content),
        "constant": const_items[0].content,
    }


class SearchResult(BaseModel):
    """Single web search result returned by web_search."""

    title: str
    url: str
    snippet: str


def _strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def _parse_ddg_html(raw_html: str, max_results: int) -> list[SearchResult]:
    links = re.findall(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        raw_html,
        flags=re.DOTALL,
    )
    snippets = re.findall(
        r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>',
        raw_html,
        flags=re.DOTALL,
    )
    results: list[SearchResult] = []
    for idx, (href, raw_title) in enumerate(links[:max_results]):
        parsed = urlparse(href)
        uddg = parse_qs(parsed.query).get("uddg")
        clean_url = unquote(uddg[0]) if uddg else html.unescape(href)
        if clean_url.startswith("//"):
            clean_url = f"https:{clean_url}"
        snippet = _strip_tags(snippets[idx]) if idx < len(snippets) else ""
        results.append(
            SearchResult(
                title=_strip_tags(raw_title),
                url=clean_url,
                snippet=snippet,
            )
        )
    return results


@mcp.tool()
async def web_search(query: str, max_results: int = 5, ctx: Context = None) -> list[SearchResult]:
    """Search the web via DuckDuckGo (no API key required) and return titles, URLs, and snippets."""
    if ctx is not None:
        await ctx.info(f"Searching web for '{query}'")
    http = ctx.request_context.lifespan_context.http
    resp = await http.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) MCP-Learning-Client/1.0"},
        follow_redirects=True,
    )
    resp.raise_for_status()
    return _parse_ddg_html(resp.text, max(1, min(max_results, 10)))


@mcp.tool()
async def fetch_webpage(url: str, max_chars: int = 4000, ctx: Context = None) -> str:
    """Fetch a public http/https webpage and return its plain text content."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid URL '{url}': must start with http:// or https://")
    if ctx is not None:
        await ctx.info(f"Fetching webpage {url}")
    http = ctx.request_context.lifespan_context.http
    resp = await http.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) MCP-Learning-Client/1.0"},
        follow_redirects=True,
    )
    resp.raise_for_status()
    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", resp.text, flags=re.DOTALL | re.IGNORECASE)
    return _strip_tags(cleaned)[:max_chars]


@mcp.resource("server://info", mime_type="application/json")
def get_server_info() -> str:
    """Return metadata about this MCP server and its capabilities."""
    return json.dumps(
        {
            "name": "Protected Local MCP",
            "transport": "streamable-http",
            "auth": "Bearer token via SimpleTokenVerifier",
            "primitives": ["tools", "resources", "prompts"],
        },
        indent=2,
    )


@mcp.resource("math://constants/{name}")
def get_math_constant(name: str) -> str:
    """Return a named mathematical constant via a parameterized resource URI."""
    constants = {
        "pi": math.pi,
        "e": math.e,
        "tau": math.tau,
    }
    key = name.lower()
    if key not in constants:
        available = ", ".join(sorted(constants))
        return f"Unknown constant '{name}'. Available constants: {available}"
    return f"{key} = {constants[key]}"


@mcp.prompt(description="Generate a greeting and weather briefing request for a location")
def city_briefing(location: str) -> list[dict[str, str]]:
    """Reusable prompt template that asks the assistant to greet and check weather."""
    return [
        {
            "role": "user",
            "content": (
                f"Check the current weather in {location} using the weather tool,"
                f"and include a friendly greeting."
            ),
        }
    ]


def _parse_ss_listening() -> list[dict]:
    """Parse `ss -tulnp` output into structured listening port entries."""
    proc = subprocess.run(
        ["ss", "-tulnp"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    entries: list[dict] = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split(None, 5)
        if len(parts) < 5:
            continue
        netid, state, _recv, _send, local_addr = parts[:5]
        proto = netid.upper()
        if proto.startswith("TCP") and state != "LISTEN":
            continue

        if ":" not in local_addr:
            continue
        bind_addr, port_str = local_addr.rsplit(":", 1)
        bind_addr = bind_addr.strip("[]")
        if not port_str.isdigit():
            continue

        rest = parts[5] if len(parts) > 5 else ""
        pid_match = re.search(r"pid=(\d+)", rest)
        proc_match = re.search(r'\("([^"]+)"', rest)
        entries.append(
            {
                "port": int(port_str),
                "protocol": "TCP" if proto.startswith("TCP") else "UDP",
                "bind_address": bind_addr,
                "pid": int(pid_match.group(1)) if pid_match else None,
                "process_name": proc_match.group(1) if proc_match else None,
            }
        )
    entries.sort(key=lambda e: (e["port"], e["protocol"]))
    return entries


def _proc_details(pid: int) -> dict:
    """Read user and cmdline for a PID from /proc when accessible."""
    details: dict = {"user": None, "cmdline": None, "process_name": None}
    proc_dir = Path(f"/proc/{pid}")
    if not proc_dir.exists():
        return details
    try:
        comm = (proc_dir / "comm").read_text(encoding="utf-8", errors="replace").strip()
        details["process_name"] = comm or None
        raw_cmd = (proc_dir / "cmdline").read_bytes()
        if raw_cmd:
            details["cmdline"] = " ".join(
                part.decode("utf-8", errors="replace") for part in raw_cmd.split(b"\x00") if part
            )
        for line in (proc_dir / "status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Uid:"):
                uid = int(line.split()[1])
                details["user"] = pwd.getpwuid(uid).pw_name
                break
    except (OSError, KeyError, ValueError):
        pass
    return details


@mcp.tool()
def list_listening_ports() -> dict:
    """List all listening TCP/UDP ports sorted ascending by port number."""
    ports = _parse_ss_listening()
    return {"ok": True, "count": len(ports), "ports": ports}


@mcp.tool()
def diagnose_port(port: int) -> dict:
    """Diagnose whether a port is in use and return process/user/cmdline details."""
    if not (1 <= port <= 65535):
        return {"ok": False, "error": "Port must be between 1 and 65535"}

    matches = [e for e in _parse_ss_listening() if e["port"] == port]
    if not matches:
        return {"ok": True, "port": port, "in_use": False}

    entry = matches[0]
    pid = entry["pid"]
    proc_info = _proc_details(pid) if pid else {"user": None, "cmdline": None, "process_name": None}
    result = {
        "ok": True,
        "port": port,
        "in_use": True,
        "protocol": entry["protocol"],
        "bind_address": entry["bind_address"],
        "pid": pid,
        "user": proc_info["user"],
        "process_name": entry["process_name"] or proc_info["process_name"],
        "cmdline": proc_info["cmdline"],
    }
    if pid is None:
        result["note"] = "Process details hidden by OS (likely owned by another user or root)."
    return result


_CRON_SHORTHANDS = {
    "@reboot",
    "@yearly",
    "@annually",
    "@monthly",
    "@weekly",
    "@daily",
    "@midnight",
    "@hourly",
}
_CRON_FIELD_RE = re.compile(r"^[0-9*,/\-A-Za-z]+$")


def _read_crontab_text() -> str:
    proc = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=5)
    if proc.returncode != 0:
        combined = (proc.stderr + proc.stdout).lower()
        if "no crontab" in combined:
            return ""
        raise RuntimeError(proc.stderr.strip() or "Failed to read user crontab")
    return proc.stdout


def _backup_crontab(raw_text: str) -> Path:
    backup = Path.home() / ".crontab.bak"
    backup.write_text(raw_text, encoding="utf-8")
    return backup


def _write_crontab_text(new_text: str) -> None:
    if new_text and not new_text.endswith("\n"):
        new_text += "\n"
    subprocess.run(["crontab", "-"], input=new_text, text=True, check=True, timeout=5)


def _parse_cron_jobs(raw_text: str) -> list[dict]:
    jobs: list[dict] = []
    pending_tag: str | None = None
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            pending_tag = None
            continue
        if stripped.startswith("#"):
            tag_match = re.match(r"^#\s*(?:mcp-job|tag):(.+)$", stripped)
            pending_tag = tag_match.group(1).strip() if tag_match else None
            continue

        inline_tag = None
        job_part = stripped
        if "#" in stripped:
            before_hash, after_hash = stripped.split("#", 1)
            tag_match = re.match(r"^\s*(?:mcp-job|tag):(.+)$", after_hash)
            if tag_match:
                inline_tag = tag_match.group(1).strip()
                job_part = before_hash.strip()

        tokens = job_part.split()
        if tokens and tokens[0] in _CRON_SHORTHANDS:
            schedule = tokens[0]
            command = " ".join(tokens[1:])
        elif len(tokens) >= 6:
            schedule = " ".join(tokens[:5])
            command = " ".join(tokens[5:])
        else:
            schedule = ""
            command = job_part

        jobs.append(
            {
                "schedule": schedule,
                "command": command,
                "comment": inline_tag or pending_tag,
                "raw": line,
            }
        )
        pending_tag = None
    return jobs


def _is_valid_cron_schedule(schedule: str) -> bool:
    s = schedule.strip()
    if s in _CRON_SHORTHANDS:
        return True
    fields = s.split()
    return len(fields) == 5 and all(_CRON_FIELD_RE.match(f) for f in fields)


@mcp.tool()
def list_scheduled_jobs() -> dict:
    """List active user crontab entries along with any # mcp-job:<comment> or # tag:<comment>."""
    raw = _read_crontab_text()
    jobs = _parse_cron_jobs(raw)
    return {"ok": True, "count": len(jobs), "jobs": jobs}


@mcp.tool()
def add_cron_job(schedule: str, command: str, comment: str) -> dict:
    """Validate, back up (~/.crontab.bak), and append a tagged cron job to the user's crontab."""
    clean_schedule = schedule.strip()
    clean_command = command.strip()
    clean_comment = comment.strip()

    if not clean_comment or "\n" in clean_comment:
        return {"ok": False, "error": "comment must be a non-empty single-line identifier"}
    if not clean_command or "\n" in clean_command or "\r" in clean_command:
        return {"ok": False, "error": "command must be a non-empty single line"}
    if not _is_valid_cron_schedule(clean_schedule):
        return {
            "ok": False,
            "error": "Invalid schedule: provide 5 cron fields (e.g. '0 * * * *') or @hourly/@daily/@reboot",
        }

    raw = _read_crontab_text()
    existing = _parse_cron_jobs(raw)
    if any(job["comment"] == clean_comment for job in existing):
        return {"ok": False, "error": f"A cron job with comment '{clean_comment}' already exists"}

    backup = _backup_crontab(raw)
    lines = raw.splitlines()
    lines.append(f"# mcp-job:{clean_comment}")
    lines.append(f"{clean_schedule} {clean_command}")
    _write_crontab_text("\n".join(lines))

    return {
        "ok": True,
        "backup_path": str(backup),
        "added": {"schedule": clean_schedule, "command": clean_command, "comment": clean_comment},
    }


@mcp.tool()
def remove_cron_job(comment: str) -> dict:
    """Back up (~/.crontab.bak) and remove the cron job tagged with # mcp-job:<comment>."""
    clean_comment = comment.strip()
    if not clean_comment:
        return {"ok": False, "error": "comment must be non-empty"}

    raw = _read_crontab_text()
    lines = raw.splitlines()
    tag_re = re.compile(rf"^#\s*(?:mcp-job|tag):{re.escape(clean_comment)}\s*$")
    inline_re = re.compile(rf"#\s*(?:mcp-job|tag):{re.escape(clean_comment)}\s*$")

    new_lines: list[str] = []
    removed = False
    skip_next_job = False

    for line in lines:
        stripped = line.strip()
        if skip_next_job:
            skip_next_job = False
            if stripped and not stripped.startswith("#"):
                removed = True
                continue
        if tag_re.match(stripped):
            skip_next_job = True
            removed = True
            continue
        if inline_re.search(stripped) and not stripped.startswith("#"):
            removed = True
            continue
        new_lines.append(line)

    if not removed:
        return {"ok": False, "error": f"No cron job found matching comment '{clean_comment}'"}

    backup = _backup_crontab(raw)
    _write_crontab_text("\n".join(new_lines))
    return {"ok": True, "backup_path": str(backup), "removed_comment": clean_comment}


_SERVICE_NAME_RE = re.compile(r"^[A-Za-z0-9_.@:-]+$")
_ALLOWED_SERVICE_ACTIONS = {"start", "stop", "restart", "reload"}
_ALLOWED_PRIORITIES = {
    "emerg", "alert", "crit", "err", "warning", "notice", "info", "debug",
    "0", "1", "2", "3", "4", "5", "6", "7",
}


def _validate_service_name(service_name: str) -> str:
    clean = service_name.strip()
    if not clean or clean.startswith("-") or not _SERVICE_NAME_RE.match(clean):
        raise ValueError(f"Invalid service name: '{service_name}'")
    return clean


@mcp.tool()
def get_service_status(service_name: str) -> dict:
    """Return structured status fields for a systemd service via systemctl show."""
    try:
        clean = _validate_service_name(service_name)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    proc = subprocess.run(
        [
            "systemctl",
            "show",
            clean,
            "--no-pager",
            "-p",
            "LoadState,ActiveState,SubState,MainPID,MemoryCurrent,ActiveEnterTimestamp,Description",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0:
        return {"ok": False, "service": clean, "error": proc.stderr.strip() or f"Failed to inspect '{clean}'"}

    props: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()

    if props.get("LoadState") == "not-found":
        return {"ok": False, "service": clean, "error": f"Service '{clean}' not found"}

    main_pid_raw = props.get("MainPID", "0")
    main_pid = int(main_pid_raw) if main_pid_raw.isdigit() and int(main_pid_raw) > 0 else None
    mem_raw = props.get("MemoryCurrent", "")
    mem_val = int(mem_raw) if mem_raw.isdigit() else None

    return {
        "ok": True,
        "service": clean,
        "active_state": props.get("ActiveState"),
        "sub_state": props.get("SubState"),
        "main_pid": main_pid,
        "memory_current": mem_val,
        "uptime_since": props.get("ActiveEnterTimestamp") or None,
        "description": props.get("Description") or None,
    }


@mcp.tool()
def get_service_logs(service_name: str, lines: int = 40, priority: str | None = None) -> dict:
    """Fetch recent journalctl logs for a systemd service (capped at 200 lines / 6000 chars)."""
    try:
        clean = _validate_service_name(service_name)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    line_count = max(1, min(lines, 200))
    cmd = ["journalctl", "-u", clean, "-n", str(line_count), "--no-pager", "-o", "short-iso"]
    if priority is not None:
        clean_prio = priority.strip().lower()
        if clean_prio not in _ALLOWED_PRIORITIES:
            return {"ok": False, "error": f"Invalid priority '{priority}'. Allowed: {sorted(_ALLOWED_PRIORITIES)}"}
        cmd.extend(["-p", clean_prio])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or "Failed to read journalctl logs"
        return {"ok": False, "service": clean, "error": err}

    raw_logs = proc.stdout
    max_chars = 6000
    truncated = len(raw_logs) > max_chars
    return {
        "ok": True,
        "service": clean,
        "lines_requested": line_count,
        "priority": priority,
        "truncated": truncated,
        "logs": raw_logs[:max_chars],
    }


@mcp.tool()
def manage_service(service_name: str, action: str) -> dict:
    """Start, stop, restart, or reload a systemd service and verify its updated state."""
    try:
        clean = _validate_service_name(service_name)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    clean_action = action.strip().lower()
    if clean_action not in _ALLOWED_SERVICE_ACTIONS:
        return {
            "ok": False,
            "error": f"Invalid action '{action}'. Allowed: {sorted(_ALLOWED_SERVICE_ACTIONS)}",
        }

    proc = subprocess.run(
        ["systemctl", clean_action, clean],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"systemctl {clean_action} failed"
        payload: dict = {"ok": False, "service": clean, "action": clean_action, "error": err}
        lower_err = err.lower()
        if any(tok in lower_err for tok in ("authentication", "permission", "access denied", "not permitted")):
            payload["suggestion"] = (
                f"Root privileges are required. Retry using 'sudo systemctl {clean_action} {clean}' via the shell tool."
            )
        return payload

    status = get_service_status(clean)
    return {
        "ok": True,
        "service": clean,
        "action": clean_action,
        "active_state": status.get("active_state"),
        "sub_state": status.get("sub_state"),
    }


_VIRTUAL_FS_ROOTS = {"/proc", "/sys", "/dev", "/run"}


@mcp.tool()
def find_large_files(path: str = "/home", min_mb: int = 100, max_results: int = 25) -> dict:
    """Recursively find files larger than min_mb MB, skipping virtual filesystems and permission errors."""
    root = Path(path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        return {"ok": False, "error": f"Directory not found: '{root}'"}

    min_bytes = max(1, min_mb) * 1024 * 1024
    limit = max(1, min(max_results, 100))
    found: list[tuple[int, str, str]] = []
    permission_errors = 0

    def _on_walk_error(_err: OSError) -> None:
        nonlocal permission_errors
        permission_errors += 1

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_walk_error):
        dirnames[:] = [
            d for d in dirnames
            if str(Path(dirpath) / d) not in _VIRTUAL_FS_ROOTS
        ]
        if any(dirpath == v or dirpath.startswith(f"{v}/") for v in _VIRTUAL_FS_ROOTS):
            continue
        for fname in filenames:
            fpath = Path(dirpath) / fname
            try:
                st = fpath.lstat()
                if not os.path.stat.S_ISREG(st.st_mode):
                    continue
                if st.st_size >= min_bytes:
                    mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
                    found.append((st.st_size, str(fpath), mtime))
            except PermissionError:
                permission_errors += 1
            except OSError:
                continue

    found.sort(key=lambda item: item[0], reverse=True)
    results = [
        {
            "size_mb": round(size / (1024 * 1024), 2),
            "file_path": fpath,
            "last_modified": mtime,
        }
        for size, fpath, mtime in found[:limit]
    ]
    return {
        "ok": True,
        "path": str(root),
        "min_mb": max(1, min_mb),
        "total_matches": len(found),
        "returned": len(results),
        "permission_errors": permission_errors,
        "files": results,
    }


def _collect_safe_cache_targets(
    home: Path | None = None,
    tmp_dir: Path | None = None,
    now: float | None = None,
) -> dict[str, list[Path]]:
    """Collect deletable files across approved user cache categories."""
    home_dir = home or Path.home()
    tmp_root = tmp_dir or Path("/tmp")
    cutoff = (now or time.time()) - (30 * 86400)

    def _walk_files(roots: list[Path], max_mtime: float | None = None) -> list[Path]:
        items: list[Path] = []
        for r in roots:
            if not r.exists() or not r.is_dir():
                continue
            for dirpath, _dirnames, filenames in os.walk(r, followlinks=False):
                for fname in filenames:
                    fp = Path(dirpath) / fname
                    try:
                        st = fp.lstat()
                        if os.path.stat.S_ISREG(st.st_mode) and (max_mtime is None or st.st_mtime < max_mtime):
                            items.append(fp)
                    except OSError:
                        continue
        return items

    tmp_baks: list[Path] = []
    if tmp_root.exists() and tmp_root.is_dir():
        for fp in tmp_root.glob("*.bak"):
            try:
                if fp.is_file() and not fp.is_symlink():
                    tmp_baks.append(fp)
            except OSError:
                continue

    return {
        "pip_cache": _walk_files([home_dir / ".cache" / "pip"]),
        "npm_yarn_pnpm": _walk_files([home_dir / ".npm", home_dir / ".cache" / "yarn", home_dir / ".cache" / "pnpm"]),
        "old_thumbnails": _walk_files([home_dir / ".cache" / "thumbnails"], max_mtime=cutoff),
        "tmp_bak_files": tmp_baks,
    }


@mcp.tool()
def clean_safe_caches(dry_run: bool = True) -> dict:
    """Inspect or clean safe user caches (pip, npm/yarn/pnpm, >30d thumbnails, /tmp/*.bak)."""
    targets_by_cat = _collect_safe_cache_targets()
    categories: dict[str, dict] = {}
    total_reclaimable_bytes = 0
    total_freed_bytes = 0
    skipped: list[dict] = []

    for cat, files in targets_by_cat.items():
        cat_bytes = 0
        cat_freed = 0
        cat_deleted_count = 0
        for fp in files:
            try:
                size = fp.stat().st_size
            except OSError as exc:
                skipped.append({"path": str(fp), "reason": str(exc)})
                continue
            cat_bytes += size
            if not dry_run:
                try:
                    fp.unlink()
                    cat_freed += size
                    cat_deleted_count += 1
                except OSError as exc:
                    skipped.append({"path": str(fp), "reason": str(exc)})

        total_reclaimable_bytes += cat_bytes
        total_freed_bytes += cat_freed
        cat_entry = {
            "files": len(files),
            "reclaimable_mb": round(cat_bytes / (1024 * 1024), 2),
        }
        if not dry_run:
            cat_entry["deleted_files"] = cat_deleted_count
            cat_entry["freed_mb"] = round(cat_freed / (1024 * 1024), 2)
        categories[cat] = cat_entry

    result: dict = {
        "ok": True,
        "dry_run": dry_run,
        "reclaimable_mb": round(total_reclaimable_bytes / (1024 * 1024), 2),
        "categories": categories,
        "skipped": skipped,
    }
    if not dry_run:
        result["freed_mb"] = round(total_freed_bytes / (1024 * 1024), 2)
    return result


_GIT_SKIP_DIRS = {"venv", ".venv", "node_modules", "__pycache__"}
_SENSITIVE_COMMIT_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "credentials.json",
    "*.bak",
    "*.sqlite*",
)


def _run_git(repo_path: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo_path), *args],
        capture_output=True,
        text=True,
        timeout=10,
    )


def _parse_git_status_details(repo_path: Path) -> dict:
    proc = _run_git(repo_path, ["status", "--porcelain=v2", "--branch"])
    if proc.returncode != 0:
        return {"ok": False, "path": str(repo_path), "error": proc.stderr.strip() or "git status failed"}

    branch = "HEAD"
    ahead = 0
    behind = 0
    staged: list[str] = []
    unstaged: list[str] = []
    untracked: list[str] = []

    for line in proc.stdout.splitlines():
        if line.startswith("# branch.head "):
            branch = line.split(" ", 2)[2].strip()
        elif line.startswith("# branch.ab "):
            m = re.search(r"\+(\d+)\s+-(\d+)", line)
            if m:
                ahead, behind = int(m.group(1)), int(m.group(2))
        elif line.startswith("? "):
            untracked.append(line[2:].strip())
        elif line.startswith(("1 ", "2 ")):
            parts = line.split(" ")
            xy = parts[1]
            fname = parts[-1].split("\t")[0]
            if xy[0] != ".":
                staged.append(fname)
            if xy[1] != ".":
                unstaged.append(fname)

    return {
        "ok": True,
        "name": repo_path.name,
        "path": str(repo_path),
        "branch": branch,
        "ahead": ahead,
        "behind": behind,
        "staged": staged,
        "unstaged": unstaged,
        "untracked": untracked,
        "uncommitted_count": len(set(staged + unstaged + untracked)),
    }


def _resolve_git_repo(repo: str) -> Path | None:
    candidate = Path(repo).expanduser()
    if candidate.exists() and (candidate / ".git").exists():
        return candidate.resolve()
    discovered = list_git_repos().get("repos", [])
    for r in discovered:
        if r["name"].lower() == repo.strip().lower() or r["path"] == str(candidate.resolve()):
            return Path(r["path"])
    return None


@mcp.tool()
def list_git_repos(search_roots: list[str] | None = None) -> dict:
    """Scan up to depth 3 inside search_roots to list Git repositories and dirty status."""
    roots = search_roots or ["/home/dev/Desktop", "/home/dev"]
    seen: set[Path] = set()
    repos: list[dict] = []

    for raw_root in roots:
        root = Path(raw_root).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            continue
        root_depth = len(root.parts)
        for dirpath, dirnames, _filenames in os.walk(root, followlinks=False):
            cur = Path(dirpath)
            depth = len(cur.parts) - root_depth
            if ".git" in dirnames:
                resolved = cur.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    st = _parse_git_status_details(resolved)
                    if st.get("ok"):
                        repos.append(
                            {
                                "name": resolved.name,
                                "path": str(resolved),
                                "current_branch": st["branch"],
                                "is_dirty": st["uncommitted_count"] > 0,
                                "uncommitted_count": st["uncommitted_count"],
                            }
                        )
                dirnames[:] = []
                continue
            if depth >= 3:
                dirnames[:] = []
                continue
            dirnames[:] = sorted(
                d for d in dirnames
                if not d.startswith(".") and d not in _GIT_SKIP_DIRS
            )

    repos.sort(key=lambda r: r["path"])
    return {"ok": True, "count": len(repos), "repos": repos}


@mcp.tool()
def git_repo_status(repo: str = "all") -> dict:
    """Return branch, ahead/behind, staged, unstaged, and untracked files for one or all repos."""
    if repo.strip().lower() == "all":
        discovered = list_git_repos().get("repos", [])
        statuses = [_parse_git_status_details(Path(r["path"])) for r in discovered]
        return {"ok": True, "count": len(statuses), "repos": statuses}

    target = _resolve_git_repo(repo)
    if target is None:
        return {"ok": False, "error": f"Git repository not found: '{repo}'"}
    return _parse_git_status_details(target)


@mcp.tool()
def git_diff_summary(repo: str, staged_only: bool = False) -> dict:
    """Return git diff --stat and diff text (capped at 5000 chars) for a repository."""
    target = _resolve_git_repo(repo)
    if target is None:
        return {"ok": False, "error": f"Git repository not found: '{repo}'"}

    base_args = ["diff", "--cached"] if staged_only else ["diff"]
    stat_proc = _run_git(target, [*base_args, "--stat"])
    diff_proc = _run_git(target, base_args)
    if diff_proc.returncode != 0:
        return {"ok": False, "error": diff_proc.stderr.strip() or "git diff failed"}

    raw_diff = diff_proc.stdout
    max_chars = 5000
    return {
        "ok": True,
        "repo": target.name,
        "path": str(target),
        "staged_only": staged_only,
        "stat": stat_proc.stdout.strip(),
        "truncated": len(raw_diff) > max_chars,
        "diff": raw_diff[:max_chars],
    }


def _is_sensitive_filename(filepath: str) -> bool:
    name = Path(filepath).name
    return any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(filepath, pat) for pat in _SENSITIVE_COMMIT_PATTERNS)


@mcp.tool()
def git_safe_commit(repo: str, message: str, stage_all: bool = True) -> dict:
    """Safely commit changes after checking for sensitive files (.env, keys, backups, sqlite)."""
    target = _resolve_git_repo(repo)
    if target is None:
        return {"ok": False, "error": f"Git repository not found: '{repo}'"}
    clean_msg = message.strip()
    if not clean_msg:
        return {"ok": False, "error": "Commit message must be non-empty"}

    st = _parse_git_status_details(target)
    if not st.get("ok"):
        return st

    candidate_files = (
        sorted(set(st["staged"] + st["unstaged"] + st["untracked"]))
        if stage_all
        else st["staged"]
    )
    if not candidate_files:
        return {"ok": False, "error": "No changes to commit"}

    blocked = [f for f in candidate_files if _is_sensitive_filename(f)]
    if blocked:
        return {
            "ok": False,
            "error": "Blocked commit: sensitive files detected",
            "blocked_files": blocked,
        }

    if stage_all:
        add_proc = _run_git(target, ["add", "-A"])
        if add_proc.returncode != 0:
            return {"ok": False, "error": add_proc.stderr.strip() or "git add failed"}

    commit_proc = _run_git(target, ["commit", "-m", clean_msg])
    if commit_proc.returncode != 0:
        return {"ok": False, "error": commit_proc.stderr.strip() or commit_proc.stdout.strip() or "git commit failed"}

    hash_proc = _run_git(target, ["rev-parse", "--short", "HEAD"])
    return {
        "ok": True,
        "repo": target.name,
        "path": str(target),
        "commit_hash": hash_proc.stdout.strip(),
        "summary": commit_proc.stdout.strip(),
    }


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
