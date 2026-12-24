# Agent Harness

A Python coding agent for Qwen4-35B-A3B and Qwen3-Coder-Next. Run it in a terminal or use it from Continue in Android Studio. It uses Python 3.10 or later and the standard library. The model runs separately behind an OpenAI-compatible chat completions endpoint.

The [optional Qwen4 server](server/README.md) runs llama.cpp on Linux. Its request log can be matched to the Continue bridge log by request ID.

The harness selects tools locally on each turn. A greeting sends no tool definitions. For a request like “Read settings.gradle.kts and explain what it does,” Python reads the file first. If the file fits in one page, Qwen can answer with one model call.

## Try it locally

From the repository root, run the offline tests. They use temporary projects and simulated model responses.

```sh
python3 -m unittest -v
```

The terminal agent defaults to Qwen4-35B-A3B on `~/llm/qwen4.sock` and reads the private key from `~/llm/api.key`. With that server running, try the live check and a read-only task.

```sh
python3 . --check
python3 . -w . "Read routing.py and explain how tool selection works."
```

The live check asks Qwen to retrieve a random code from a temporary file. It exercises model-requested tool use and the follow-up completion. For a remote server, pass the API base and key file explicitly. Replace the example URL with your own trusted endpoint.

```sh
python3 . --base-url https://qwen.example.com/v1 --key-file ~/.qwen/api.key -w .
```

Omit the task to start a conversation. Use `/tools` to see registered tools, `/reset` to clear the last four exchanges, and `/quit` to exit. Without `-w`, the agent has no workspace access. For another compatible model alias in the terminal, pass `--model`.

## Terminal tool selection

| Request | What happens |
| --- | --- |
| Hello | No tools |
| List the project files | Qwen can call `list_files` |
| Read app/build.gradle.kts | Python calls `read_file` before inference |
| Find usages of MainActivity | Qwen can call `search_text` |
| Find the launcher and show me its Kotlin file | Qwen can search and read |
| Rename foo to bar in Main.kt | Qwen can read the file and propose a replacement if `--edit` is enabled |

[The routing rules](routing.py) recognize English requests, file paths and short follow-ups. For a direct read, use the exact project-relative path. Quote paths containing spaces. The harness sends the numbered text as a tool result. It can offer `read_file` for more pages and drops tool results between turns. Multiple files, line ranges and edits use the regular tool loop.

If the rules miss your intent, prefix the message with `[tools=none]`, `[tools=all]` or a list such as `[tools=read_file,search_text]`. The prefix applies to one turn and can only select registered tools. To compare direct and model-requested reads, repeat the same question with `[tools=read_file]`.

Each turn allows up to eight tool calls. The trace shows the selected tools, elapsed time per request and input tokens when the server reports them. Token counts can include cached context.

## Fixed workspace access

Tools run on the machine where you start Python, inside the directory selected with `-w`. The workspace is read-only by default. To review edits, run `python3 . -w . --edit` in an interactive terminal. Each proposed replacement must match a unique block in an existing file. Inspect the diff and type `yes` to apply it. Press Enter to decline. Approved edits persist if a later request fails.

The agent has no shell tool. It skips hidden paths, symlinks, common credentials and several build directories. Reads are limited to regular UTF-8 files of at most 512 KiB, 80 lines per page and 4,000 characters per tool result. Literal searches inspect up to 1,000 candidate files and return up to 25 matches.

Use a trusted project directory and keep secrets outside it. Filename filters cannot detect every secret. Prompts and file excerpts go to the model server. Use HTTPS or a trusted private network.

## Switch agents in Android Studio

Use a Continue v1 configuration at `~/.continue/config.yaml` with a block-style `models` list. To use the Python agent by itself, start with `models: []`. The bridge adds one local model for all projects.

1. Run the bridge from source on the IDE machine, or [build the portable archive](#build-the-portable-archive) and copy it to your home directory.
2. Put the server key in `~/.config/qwen-agent/upstream.key` on the IDE machine. Restrict access to your account. On Linux, use mode `0700` for the directory and `0600` for the file.
3. Set `QWEN_AGENT_UPSTREAM` to your trusted model API base, including `/v1`. It defaults to `http://127.0.0.1:8081/v1`. Replace the example address, start the bridge and leave it running.

```sh
export QWEN_AGENT_UPSTREAM=https://qwen.example.com/v1
python3 ~/qwen-agent.pyz --continue --model Qwen4-35B-A3B --key-file ~/.config/qwen-agent/upstream.key
```

In Windows PowerShell, use the equivalent commands.

```powershell
$env:QWEN_AGENT_UPSTREAM = "https://qwen.example.com/v1"
python "$HOME/qwen-agent.pyz" --continue --model Qwen4-35B-A3B --key-file "$HOME/.config/qwen-agent/upstream.key"
```

For a source checkout, substitute the path to the checkout for the archive. In Continue, select **Local Config** and **Python agent - Qwen4-35B-A3B** for chat, edit and apply. Start a fresh conversation when switching models. A workspace-specific profile selected in the IDE can override these defaults.

Existing direct entries can stay in the list for comparisons. If you omit `--key-file`, the bridge requires a direct entry with the matching model and API address and a literal 64-character hexadecimal key.

| Mode | Project access |
| --- | --- |
| Chat | The model sees conversation text and IDE context you attach. |
| Plan | The harness can request read-only tools from Continue. |
| Agent | Continue can perform project operations according to its tool policies and approvals. |

The bridge listens on `127.0.0.1:8765` with a separate random token. Each request carries the originating conversation and available tools. Python selects tools and returns calls to that IDE window. For an explicit read in Plan or Agent, the harness can request `read_file` before inference. Continue resolves paths inside the requesting project and sends the results back for the next step. Python keeps no shared workspace path or conversation history. The IDE controls tool execution, including edits and terminal commands.

The bridge omits tools for greetings and simple general questions. For a self-contained calculation such as `What is 4*4?`, it sends Qwen just the current question and system or developer instructions. Continue keeps the full conversation for later turns. A follow-up such as `Multiply it by 4` still includes the conversation.

The bridge accepts requests from multiple IDE windows. When Continue closes a request, the bridge closes its connection to the model server. A single-slot server may need to finish its current batch before another request can run. The trace shows cancellation events, selected tools, input token counts when available and elapsed time.

For the original fixed-workspace Chat integration, start the bridge with `--continue -w /path/to/project` instead. Its Python tools always use that path, regardless of which IDE window requests them. Add `--edit` for terminal approval of each change.

On Linux, adapt [the example user service](qwen-agent.service.example) to start the project-independent bridge at login. Set the API base and model before installing it as `~/.config/systemd/user/qwen-agent.service`. Run `systemctl --user daemon-reload` and `systemctl --user enable --now qwen-agent`. View the trace with `journalctl --user -u qwen-agent -f`.

### Debug requests

Add `--debug-log` to the bridge command to record authenticated Continue requests in `~/.local/state/qwen-agent/debug.jsonl` on the IDE machine. Logging is off by default. To change it for a user service, edit its `ExecStart` line and run `systemctl --user daemon-reload && systemctl --user restart qwen-agent` between requests.

Follow the log with `jq` on the IDE machine.

```sh
tail -n 10 -F ~/.local/state/qwen-agent/debug.jsonl | jq --unbuffered .
```

Each line is one JSON event. Match `request_id` across events, even when requests overlap. Times are UTC and `elapsed_ms` is measured from the start of the request.

When logging is enabled, the bridge also sends the 16-digit hexadecimal ID as the `X-Request-ID` HTTP header. A server that records this header can correlate the model request with the bridge trace. The ID stays outside the model prompt.

| Event | Contents |
| --- | --- |
| `continue_request` | Original request body, including supplied history, system instructions and tool schemas |
| `routing` | Available and selected IDE tools, removed message count and whether a direct read bypassed inference |
| `qwen_request` | Outgoing JSON body after prompt and tool selection |
| `qwen_result` | Model round-trip time, finish reason and token usage when available |
| `continue_response` | Assistant text or tool calls returned to the IDE |
| `error` or `cancelled` | Rejected request, model error or disconnected client |

For a direct read, the bridge returns a tool call without contacting Qwen. Continue sends the tool result in a new request. Match the call's `id` to the result's `tool_call_id`.

The log excludes HTTP headers and masks the configured keys and common credential fields. Prompts, source code, tool output and replies can still contain sensitive information. Keep these files private. On Linux the log directory must be owner-only and files are created with mode `0600`. The bridge rotates the log at 10 MiB and retains three previous files. Disabling logging leaves existing files intact.

### Backup and restore

On first launch the bridge verifies a private backup of the Continue configuration in `~/.continue/.qwen-agent-backups/`. These backups contain credentials. Both all-project and fixed-workspace profiles use a 32,768-token context window. The bridge updates an older numeric context setting in its own entry on startup and preserves the local token. Configure the model server with the same window.

To remove the Python option, stop the bridge with Ctrl+C or run `systemctl --user disable --now qwen-agent` for a user service. Then run the following command on the IDE machine.

```sh
python3 ~/qwen-agent.pyz --restore-continue
```

The command backs up the current configuration and removes only the generated block. It stops if the block contains unrecognized edits.

## Build the portable archive

From the repository root, package the runtime modules. The archive excludes local settings, credentials and tests.

```sh
mkdir -p dist
python3 -m zipfile -c dist/qwen-agent.pyz __main__.py harness.py routing.py qwen.py workspace.py continue_bridge.py continue_config.py debug_log.py
python3 dist/qwen-agent.pyz --help
```

## Extend the agent

[The harness](harness.py) runs the conversation loop. [The client](qwen.py) handles HTTP. [The bridge](continue_bridge.py) translates Continue requests. To add a tool, define a method on [Workspace](workspace.py) with typed `str` or `int` parameters, a short docstring and a string result. Register it in `Workspace.tools()`. Ask for the tool by name or add a routing rule and cover it in [the routing tests](tests/test_routing.py).
