# Agent Harness

Use **Qwen4-35B-A3B** from Continue in Android Studio or from a terminal. The Python agent selects tools for each request. The optional [Linux server](server/README.md) runs the model with llama.cpp. The server and Continue configuration both use a **32,768-token context window**.

```text
Continue in Android Studio ──► Python bridge on 127.0.0.1:8765 ──┐
Continue with Quick Chat ────────────────────────────────────────┴─► Qwen4 on port 8081
Terminal on the model host ────────────────────────────────────────► ~/llm/qwen4.sock
```

[**qwen.py**](qwen.py) is the client used by the terminal and the bridge. [**server/qwen4.py**](server/qwen4.py) starts the model and accepts requests. Only the model host needs the server package, weights and llama.cpp.

- [Set up Continue and switch between the agent and direct Chat](#switch-agents-in-android-studio)
- [Run the terminal agent](#try-it-locally)
- [Trace a request on both machines](#debug-requests)
- [Update an existing installation](#update-an-existing-installation)

## Switch agents in Android Studio

In Continue, choose **Local Config**. Select **Python agent - Qwen4-35B-A3B** for Chat, Edit and Apply. Chat, Plan and Agent share the Chat selection. The same configuration works across imported projects. If a project has its own profile selected, switch it to Local Config.

| Mode | Who handles project access? |
| --- | --- |
| Chat | Continue supplies the conversation and attached context. |
| Plan | The bridge limits the available IDE tools to inspection. |
| Agent | Continue runs tools in the requesting IDE window, subject to its permissions and approvals. |
| Edit and Apply | Continue sends the editing prompt through the bridge and handles the change in the IDE. |

To compare the two paths, switch the Chat selector to a direct model such as **Qwen4 - Quick Chat** and start a fresh conversation with the same question and attachments. Switch back to **Python agent - Qwen4-35B-A3B** to restore routing. A direct entry points at the model server and uses its key. The bridge preserves existing direct entries and only creates its own entry.

### First setup on the IDE machine

Use Python 3.10 or later. The bridge and terminal agent use the standard library. Start the [included server](server/README.md) or have an OpenAI-compatible chat completions endpoint ready.

1. Use a checkout on the IDE machine or [build the archive](#build-the-portable-archive) and copy it to `~/qwen-agent.pyz` there.
2. Open `~/.continue/config.yaml`. Keep your existing v1 configuration with a top-level block list of models. For a new file, use the minimal example below.
3. Put the model server's key in `~/.config/qwen-agent/upstream.key` on the IDE machine. On Linux, restrict the directory to mode `0700` and the file to `0600`. The bridge generates a separate token for Continue.

```yaml
name: Local Config
version: 1.0.0
schema: v1
models: []
```

The upstream defaults to `http://127.0.0.1:8081/v1`. For a separate model host, set `QWEN_AGENT_UPSTREAM` to its API base including `/v1`. For example, replace the URL below with your endpoint. Use plain HTTP only on a trusted network.

```sh
export QWEN_AGENT_UPSTREAM=https://qwen.example.com/v1
python3 ~/qwen-agent.pyz --continue --model Qwen4-35B-A3B --key-file ~/.config/qwen-agent/upstream.key
```

From a checkout, replace `python3 ~/qwen-agent.pyz` with `python3 .` in the repository root. In Windows PowerShell, use the equivalent commands.

```powershell
$env:QWEN_AGENT_UPSTREAM = "https://qwen.example.com/v1"
python "$HOME/qwen-agent.pyz" --continue --model Qwen4-35B-A3B --key-file "$HOME/.config/qwen-agent/upstream.key"
```

Leave the bridge running. It registers `qwen-python-agent` at `http://127.0.0.1:8765/v1` with a 32,768-token context and up to 4,096 output tokens. Select the model in Local Config and try `What is 4*4?` in Chat. If the entry is missing, use **Find Action → Continue: Restart Process** and check the selected profile.

For automatic startup on Linux, stop the foreground bridge and adapt [qwen-agent.service.example](qwen-agent.service.example). Set the upstream in the unit itself. Install it as `~/.config/systemd/user/qwen-agent.service` on the IDE machine. Start the service and check the journal for the model name.

```sh
systemctl --user daemon-reload
systemctl --user enable --now qwen-agent
journalctl --user -u qwen-agent -n 30
```

If you omit `--key-file`, the bridge looks for a direct entry with the same model, upstream URL and a literal 64-character lowercase hexadecimal key.

### How routing works

Continue sends the current conversation and available tools with each request. The bridge keeps no shared project path or conversation history. Leave off `-w` to let each IDE window use its own project.

| Example | What reaches Qwen |
| --- | --- |
| `Hello` | The conversation without tool definitions. |
| `What is 4*4?` | The question and system or developer instructions, without unrelated history or tools. |
| `Multiply it by 4` | The conversation needed to interpret the follow-up. |
| `Read settings.gradle.kts and explain what it does.` | When Continue offers a compatible `read_file`, the bridge asks the IDE to read first. Qwen receives the result on the next request. |
| `Find usages of MainActivity` | Relevant search and read tools when available. |

[Routing rules](routing.py) recognize English requests, relative paths and short follow-ups. For one turn, prefix a request with `[tools=none]`, `[tools=all]` or a list such as `[tools=read_file]`. Overrides can only select available tools. Plan still restricts the selection to inspection. Each turn allows up to eight tool calls.

### Backup and restore

Before changing the configuration, the bridge saves and verifies a private copy under `~/.continue/.qwen-agent-backups/`. Backups contain credentials. On startup it upgrades an older numeric context length in the generated block and preserves the local token. Other manual edits to that block can prevent startup or removal.

To remove the generated entry on the IDE machine, stop the bridge with Ctrl+C or `systemctl --user disable --now qwen-agent`. Use the same archive to restore the configuration.

```sh
python3 ~/qwen-agent.pyz --restore-continue
```

This backs up the current file and leaves other model entries in place.

## Try it locally

Run from the repository root. The tests use temporary projects and simulated responses. For the full suite including HTTP logging, run the tests with the [server virtual environment](server/README.md#run-from-the-repository-root).

```sh
python3 -m unittest -v
```

On the model host, the terminal agent defaults to `~/llm/qwen4.sock` and `~/llm/api.key`. The live check asks Qwen to retrieve a random code from a temporary file using a tool and report it back.

```sh
python3 . --check
python3 . -w . "Read routing.py and explain how it works."
```

For a remote endpoint, supply both `--base-url` and `--key-file`. Add `--model` for another compatible alias.

```sh
python3 . --base-url https://qwen.example.com/v1 --key-file ~/.config/qwen-agent/upstream.key -w .
```

Omit the prompt to start a conversation. Use `/tools` to list registered tools, `/reset` to clear the last four exchanges and `/quit` to exit. The terminal drops tool results between turns and caps each completion at 2,048 tokens.

### Fixed workspace access

Without `-w`, the terminal agent has no project tools. With `-w`, Python runs `list_files`, `read_file` and `search_text` inside the chosen directory. For a direct read, use the exact relative path and quote paths containing spaces. For a model-requested read, prefix the task with `[tools=read_file]`.

Run `python3 . -w . --edit` in an interactive terminal to enable `replace_text`. Each replacement must match a unique block in an existing file. Inspect the diff and type `yes` to apply it or press Enter to decline. Approved edits persist if a later request fails.

Python has no shell tool. It skips hidden paths, symlinks, common credentials and several build directories. Reads are limited to regular UTF-8 files of at most 512 KiB, 80 lines per page and 4,000 characters per result. Literal searches inspect up to 1,000 candidate files and return up to 25 matches. Keep secrets outside the workspace. Prompts and file excerpts go to the server.

For a **single fixed project** in Continue, use `--continue -w /path/to/project` with the same upstream settings. This creates a Chat-only entry called **Qwen - Python agent**. All windows use that one directory and its Python tools. Add `--edit` for terminal approval of each change.

## Debug requests

Both logs are opt-in. Add `--debug-log` to the bridge command and set [`QWEN4_DEBUG_LOG=1` on the server](server/README.md#trace-a-request). Restart the affected process while idle. After editing a systemd unit, run `systemctl --user daemon-reload` before restarting it.

| Machine | Private JSON Lines log | What to look for |
| --- | --- | --- |
| IDE | `~/.local/state/qwen-agent/debug.jsonl` | `continue_request` shows the original input. `routing` shows selected tools and removed messages. `qwen_request` shows what went upstream. `qwen_result` records duration and usage. `continue_response` shows what went back to the IDE. |
| Server | `~/.local/state/qwen4/debug.jsonl` | `server_request` and `server_response` show the model input, reply, tool calls, usage and timings when available. |

Follow the bridge log on the IDE machine with `jq`.

```sh
tail -n 10 -F ~/.local/state/qwen-agent/debug.jsonl | jq --unbuffered .
```

Match `request_id` across machines. The bridge sends it in the `X-Request-ID` header when logging is enabled. Timestamps are UTC. Each side measures `elapsed_ms` from its own request start. Look for `error` or `cancelled` if a request stops early.

A direct IDE read skips inference on its first request. Match the tool call's `id` to the next request's `tool_call_id`. Direct Quick Chat bypasses the bridge and appears only in the server log.

The bridge waits for a complete model reply before returning it to Continue, even when the IDE asks for a stream. If the panel stays blank, check `journalctl --user -u qwen4 -f` on the model host for prompt processing and generation progress.

Both logs omit HTTP headers and mask configured keys and common credential fields. Prompts, source code and replies can still contain secrets. Keep logs private. On Linux the log directories must be owner-only. Files use mode `0600` and rotate at 10 MiB with three backups. Disabling logging leaves existing files intact.

## Build the portable archive

From the repository root, package the client and bridge. The archive excludes the server, credentials, configuration and tests.

```sh
mkdir -p dist
python3 -m zipfile -c dist/qwen-agent.pyz __main__.py harness.py routing.py qwen.py workspace.py continue_bridge.py continue_config.py debug_log.py
python3 dist/qwen-agent.pyz --help
```

## Update an existing installation

Run the tests from the updated checkout. A Git pull leaves running processes and installed archives unchanged. Restart services between requests.

| Changed files | Action |
| --- | --- |
| `server/` Python modules | On the model host, [test and restart the server](server/README.md#update-the-server). |
| Agent or bridge modules | [Rebuild the archive](#build-the-portable-archive), copy it to `~/qwen-agent.pyz` on the IDE machine and run `systemctl --user restart qwen-agent` there. For a source launch, restart the bridge from the updated checkout. |
| [debug_log.py](debug_log.py) | Update both processes. They share the log writer. |
| Service examples | Review the installed units separately. Preserve local settings and reload systemd after changes. |

## Extend the agent

[The harness](harness.py) runs the tool loop. [The bridge](continue_bridge.py) handles IDE requests and [the configuration module](continue_config.py) manages the Continue entry. To add a terminal tool, define a method on [Workspace](workspace.py) with typed `str` or `int` parameters, a short docstring and a string result. Register it in `Workspace.tools()`. Ask for the tool by name or add a [routing rule](routing.py) and cover it in [the routing tests](tests/test_routing.py). Continue supplies its own tools in the all-project setup.
