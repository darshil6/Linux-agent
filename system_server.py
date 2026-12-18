"""Read-only System & Process Monitor MCP Server (stdio)."""

from collections import deque
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

WORKSPACE_ROOT = Path(__file__).resolve().parent

mcp = FastMCP("System & Process Monitor MCP (stdio)")


class DiskUsage(BaseModel):
    path: str
    total_gb: float
    used_gb: float
    free_gb: float
    used_percent: float


class SystemStats(BaseModel):
    cpu_cores: int
    load_avg_1m: float
    load_avg_5m: float
    load_avg_15m: float
    uptime_hours: float
    mem_total_gb: float
    mem_available_gb: float
    mem_used_percent: float


class PortStatus(BaseModel):
    host: str
    port: int
    is_open: bool


def _read_meminfo_kb() -> dict[str, int]:
    info: dict[str, int] = {}
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return info
    for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            val_parts = parts[1].strip().split()
            if val_parts and val_parts[0].isdigit():
                info[parts[0].strip()] = int(val_parts[0])
    return info


@mcp.tool()
def get_disk_usage(path: str = str(WORKSPACE_ROOT)) -> DiskUsage:
    """Return disk space usage (in GB and %) for a given path."""
    usage = shutil.disk_usage(path)
    gb = 1024**3
    return DiskUsage(
        path=path,
        total_gb=round(usage.total / gb, 2),
        used_gb=round(usage.used / gb, 2),
        free_gb=round(usage.free / gb, 2),
        used_percent=round((usage.used / usage.total) * 100, 1) if usage.total else 0.0,
    )


@mcp.tool()
def get_memory_and_cpu() -> SystemStats:
    """Return CPU cores, load averages, uptime, and RAM usage."""
    load1, load5, load15 = os.getloadavg()
    mem = _read_meminfo_kb()
    total_kb = mem.get("MemTotal", 0)
    avail_kb = mem.get("MemAvailable", mem.get("MemFree", 0))
    used_pct = round(((total_kb - avail_kb) / total_kb) * 100, 1) if total_kb else 0.0

    uptime_sec = 0.0
    uptime_file = Path("/proc/uptime")
    if uptime_file.exists():
        uptime_sec = float(uptime_file.read_text(encoding="utf-8").split()[0])

    return SystemStats(
        cpu_cores=os.cpu_count() or 1,
        load_avg_1m=round(load1, 2),
        load_avg_5m=round(load5, 2),
        load_avg_15m=round(load15, 2),
        uptime_hours=round(uptime_sec / 3600, 2),
        mem_total_gb=round(total_kb / (1024**2), 2),
        mem_available_gb=round(avail_kb / (1024**2), 2),
        mem_used_percent=used_pct,
    )


@mcp.tool()
def check_port(port: int, host: str = "127.0.0.1") -> PortStatus:
    """Check whether a local TCP port (e.g. 8000 or 4000) is accepting connections."""
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("For safety, check_port only allows '127.0.0.1' or 'localhost'")
    if not (1 <= port <= 65535):
        raise ValueError("Port must be between 1 and 65535")

    is_open = False
    try:
        with socket.create_connection((host, port), timeout=1.0):
            is_open = True
    except OSError:
        is_open = False
    return PortStatus(host=host, port=port, is_open=is_open)


@mcp.tool()
def list_python_processes(limit: int = 15) -> list[dict]:
    """List top running Python/Uvicorn/Node processes sorted by CPU usage."""
    proc = subprocess.run(
        ["ps", "-eo", "pid,pcpu,pmem,comm,args", "--sort=-pcpu"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    results = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, cpu, mem, comm, args = parts
        if any(k in comm.lower() or k in args.lower() for k in ("python", "uvicorn", "node")):
            results.append(
                {
                    "pid": int(pid),
                    "cpu_percent": float(cpu),
                    "mem_percent": float(mem),
                    "command": comm,
                    "args": args[:160],
                }
            )
            if len(results) >= max(1, min(limit, 50)):
                break
    return results


@mcp.tool()
def tail_workspace_log(relative_path: str, lines: int = 30) -> str:
    """Return the last N lines of a non-secret file inside the MCP workspace."""
    target = (WORKSPACE_ROOT / relative_path).resolve()
    if not target.is_relative_to(WORKSPACE_ROOT) or not target.is_file():
        raise ValueError(f"File not found inside workspace: '{relative_path}'")
    if target.name.startswith(".env") or "venv" in target.relative_to(WORKSPACE_ROOT).parts:
        raise ValueError(f"Access to '{relative_path}' is restricted")
    count = max(1, min(lines, 200))
    with target.open("r", encoding="utf-8", errors="replace") as fh:
        tail = deque(fh, maxlen=count)
    return "".join(tail)


@mcp.resource("system://summary", mime_type="application/json")
def get_system_summary() -> str:
    """Return a JSON snapshot of CPU, RAM, disk, and local MCP/gateway ports."""
    return json.dumps(
        {
            "stats": get_memory_and_cpu().model_dump(),
            "disk": get_disk_usage().model_dump(),
            "ports": {
                "mcp_server_8000": check_port(8000).is_open,
                "web_server_8500": check_port(8500).is_open,
            },
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
