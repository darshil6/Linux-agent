# Linux MCP Agent

A local, multi-server **Model Context Protocol (MCP)** assistant with a **Starlette + WebSocket web UI**, **interactive terminal chat**, **Human-in-the-Loop approvals**, **JWT scope enforcement**, and **systemd auto-start on boot**.

## Project Files

- `mcp_server.py` — Streamable HTTP MCP server (`127.0.0.1:8000/mcp`) with HS256 JWT auth & scopes, math/expression tools, weather/country/currency APIs, DuckDuckGo `web_search` & `fetch_webpage`, safe file inspection/patching, port diagnostics, user cron management, systemd/journalctl tools, disk cleanup, multi-repo Git manager, resources, and prompts.
- `notes_server.py` — `stdio` MCP server backed by SQLite (`notes.db`) with tags, soft-delete & `recover_note`, `safe_delete_note` (MCP elicitation), `search_chat_sessions`, and `summarize_notes_ai` (MCP sampling).
- `system_server.py` — `stdio` read-only system & process monitor (`get_disk_usage`, `get_memory_and_cpu`, `check_port`, `list_python_processes`, `tail_workspace_log`, `system://summary`).
- `agent.py` — Terminal chat client with `MultiServerMCPClient`, `HumanInTheLoopMiddleware` (safe TTY `sudo` approval), `ShellToolMiddleware`, `SummarizationMiddleware`, `ToolCallLimitMiddleware`, streaming output, and resumable `sessions.db` history.
- `web_server.py` — Local web backend (`127.0.0.1:8500`) serving `static/index.html`, session REST APIs, and `/ws/{session_id}` WebSocket (auto-starts `mcp_server.py` if port `8000` is not already listening).
- `static/index.html` — Dark-mode web UI with session sidebar (titles, message counts, delete confirmation), collapsible tool logs, inline Approve/Reject + masked `sudo` password modal, preset chips, `/slash` command autocomplete, and `?compact=1` popup mode.
- `launcher.py` — Global hotkey launcher that focuses an existing popup window or opens a centered `520x720` `--app` window (`http://127.0.0.1:8500?compact=1`).
- `linux-mcp-agent.service` — `systemd --user` service to run `web_server.py` (and `mcp_server.py`) automatically on boot.

---

## 1. Environment Setup

Create/activate the virtual environment and ensure dependencies are installed (skip if `venv/` is already set up):

```bash
cd /home/dev/Desktop/MCP
python3 -m venv venv
source venv/bin/activate
```

Create `/home/dev/Desktop/MCP/.env` with your keys:

```dotenv
GOOGLE_API_KEY="your-google-api-key"
MCP_API_TOKEN="your-local-mcp-secret"
# Optional: separate secret for HS256 JWT signing (defaults to MCP_API_TOKEN)
# MCP_JWT_SECRET="your-jwt-secret"
```

---

## 2. Run the Web UI (Recommended)

Start `web_server.py` (it automatically launches `mcp_server.py` on port `8000` if it isn't running, plus `notes_server.py` and `system_server.py` over `stdio`):

```bash
/home/dev/Desktop/MCP/venv/bin/python /home/dev/Desktop/MCP/web_server.py
```

Open **`http://127.0.0.1:8500`** in your browser.

---

## 3. Auto-Start on Boot (`systemd --user`)

Install and enable the user service so the MCP server and Web UI start automatically at boot:

```bash
mkdir -p ~/.config/systemd/user
cp /home/dev/Desktop/MCP/linux-mcp-agent.service ~/.config/systemd/user/linux-mcp-agent.service
systemctl --user daemon-reload
systemctl --user enable --now linux-mcp-agent.service
sudo loginctl enable-linger dev
```

Useful service commands:

```bash
systemctl --user status linux-mcp-agent.service
systemctl --user restart linux-mcp-agent.service
journalctl --user -u linux-mcp-agent.service -n 50 --no-pager
```

---

## 4. Global Desktop Hotkey Launcher (`launcher.py`)

Make `launcher.py` executable (already done if cloned/created here):

```bash
chmod +x /home/dev/Desktop/MCP/launcher.py
```

Bind it to a global shortcut in Ubuntu:

- **GUI:** **Settings → Keyboard → Keyboard Shortcuts → Custom Shortcuts → `+`**
  - **Name:** `Linux MCP Agent`
  - **Command:** `/home/dev/Desktop/MCP/launcher.py`
  - **Shortcut:** `Ctrl+Shift+M` (or `Alt+Space`)

- **CLI (`gsettings`, example using `custom0`):**

```bash
gsettings set org.gnome.settings-daemon.plugins.media-keys custom-keybindings "['/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/custom0/']"
gsettings set org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/custom0/ name 'Linux MCP Agent'
gsettings set org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/custom0/ command '/home/dev/Desktop/MCP/launcher.py'
gsettings set org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/custom0/ binding '<Primary><Shift>m'
```

---

## 5. Run the Terminal Chat Agent (Optional)

If you prefer chatting in the terminal instead of the browser:

1. Terminal 1 — start `mcp_server.py`:
   ```bash
   /home/dev/Desktop/MCP/venv/bin/python /home/dev/Desktop/MCP/mcp_server.py
   ```
2. Terminal 2 — start `agent.py`:
   ```bash
   /home/dev/Desktop/MCP/venv/bin/python /home/dev/Desktop/MCP/agent.py
   ```

Terminal commands: `exit` / `quit` to exit, `/sessions` to list saved sessions, `/use <session_id>` to switch, `/history` to view history.

---

## 6. Web UI Slash Commands

Type `/` in the web chat input box to open the autocomplete menu:

- `/health` — Full CPU, RAM, disk, and systemd service health check
- `/ports` — List all active listening TCP/UDP ports
- `/port <number>` — Diagnose what process is using a specific port
- `/logs <service>` — Fetch the last 30 `journalctl` log lines for a service
- `/service <name> <action>` — Check status or `start`/`stop`/`restart`/`reload` a service
- `/cron` — List scheduled user cron jobs
- `/clean` — Preview safe cache cleanup (`clean_safe_caches` dry run)
- `/large [path]` — Find files larger than 100 MB (defaults to `/home/dev`)
- `/git [repo_name]` — Check Git status for all discovered repos or a specific repo
- `/clear` — Start a brand-new chat session
