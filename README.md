# Agent Harness

A Python coding agent for Qwen3-Coder-Next. Run it in a terminal or use it from Continue in Android Studio. It uses Python 3.10 or later and the standard library. The model runs separately behind an OpenAI-compatible chat completions endpoint.

The harness selects tools locally on each turn. A greeting sends no tool definitions. For a request like “Read settings.gradle.kts and explain what it does,” Python reads the file first. If the file fits in one page, Qwen can answer with one model call.

## Try it locally

From the repository root, run the offline tests. They use temporary projects and simulated model responses.

```sh
python3 -m unittest -v
```

With a local llama.cpp server listening on `~/llm/qwen.sock` and a private key in `~/llm/api.key`, try the live check and a read-only task.

```sh
python3 . --check
python3 . -w . "Read routing.py and explain how tool selection works."
```

The live check asks Qwen to retrieve a random code from a temporary file. It exercises model-requested tool use and the follow-up completion. For a remote server, pass the API base and key file explicitly. Replace the example URL with your own trusted endpoint.

```sh
python3 . --base-url https://qwen.example.com/v1 --key-file ~/.qwen/api.key -w .
```

Omit the task to start a conversation. Use `/tools` to see registered tools, `/reset` to clear the last four exchanges, and `/quit` to exit. Without `-w`, the agent has no workspace access. For another compatible model alias in the terminal, pass `--model`.

## Tool selection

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

## Workspace access

Tools run on the machine where you start Python, inside the directory selected with `-w`. The workspace is read-only by default. To review edits, run `python3 . -w . --edit` in an interactive terminal. Each proposed replacement must match a unique block in an existing file. Inspect the diff and type `yes` to apply it. Press Enter to decline. Approved edits persist if a later request fails.

The agent has no shell tool. It skips hidden paths, symlinks, common credentials and several build directories. Reads are limited to regular UTF-8 files of at most 512 KiB, 80 lines per page and 4,000 characters per tool result. Literal searches inspect up to 1,000 candidate files and return up to 25 matches.

Use a trusted project directory and keep secrets outside it. Filename filters cannot detect every secret. Prompts and file excerpts go to the model server. Use HTTPS or a trusted private network.

## Switch agents in Android Studio

Use an existing Continue v1 configuration at `~/.continue/config.yaml` with a block-style `models` list. Keep your direct OpenAI-compatible `Qwen3-Coder-Next` entry. The Python bridge adds a second choice for chat and runs on the IDE machine so it can access the project there.

1. Run the bridge from source on the IDE machine, or [build the portable archive](#build-the-portable-archive) and copy it to your home directory.
2. Set `QWEN_AGENT_UPSTREAM` to the exact API base of your trusted Qwen entry, including `/v1`. Its default is `http://127.0.0.1:8080/v1`. The bridge reads a literal 64-character hexadecimal key only from the matching model and address. For other keys or secret references, supply `--key-file` explicitly.
3. Start the bridge and leave it running. Replace the example paths and address.

```sh
export QWEN_AGENT_UPSTREAM=https://qwen.example.com/v1
python3 ~/qwen-agent.pyz --continue -w ~/StudioProjects/MyProject
```

In Windows PowerShell, use the equivalent commands.

```powershell
$env:QWEN_AGENT_UPSTREAM = "https://qwen.example.com/v1"
python "$HOME/qwen-agent.pyz" --continue -w "$HOME/StudioProjects/MyProject"
```

For a source checkout, substitute the path to the checkout for the archive. Open Continue's local configuration and start a fresh conversation when switching.

| Model in Continue | Mode | Tool selection |
| --- | --- | --- |
| Qwen - Python agent | Chat | Python harness |
| Qwen3-Coder-Next | Agent | Continue |
| Qwen3-Coder-Next | Chat | Direct chat |

The bridge listens on `127.0.0.1:8765` with a separate random token. It serves one project at a time, even if a different project is active in the IDE. Restart it with a new workspace to switch projects. For edit approvals, add `--edit` and review each diff in the terminal.

On Linux, you can adapt [the example user service](qwen-agent.service.example) to start the read-only bridge at login. Set the project path and API base before installing it as `~/.config/systemd/user/qwen-agent.service`. Run `systemctl --user daemon-reload` and `systemctl --user enable --now qwen-agent`. View the trace with `journalctl --user -u qwen-agent -f`.

### Backup and restore

On first launch the bridge verifies a private backup of the Continue configuration in `~/.continue/.qwen-agent-backups/`. These backups contain credentials. Later launches reuse the local entry.

To remove the Python option, stop the bridge with Ctrl+C or run `systemctl --user disable --now qwen-agent` for a user service. Then run the following command on the IDE machine.

```sh
python3 ~/qwen-agent.pyz --restore-continue
```

The command backs up the current configuration and removes only the generated block. It stops if the block contains manual edits.

## Build the portable archive

From the repository root, package the runtime modules. The archive excludes local settings, credentials and tests.

```sh
mkdir -p dist
python3 -m zipfile -c dist/qwen-agent.pyz __main__.py harness.py routing.py qwen.py workspace.py continue_bridge.py continue_config.py
python3 dist/qwen-agent.pyz --help
```

## Extend the agent

[The harness](harness.py) runs the conversation loop. [The client](qwen.py) handles HTTP. [The bridge](continue_bridge.py) translates Continue requests. To add a tool, define a method on [Workspace](workspace.py) with typed `str` or `int` parameters, a short docstring and a string result. Register it in `Workspace.tools()`. Ask for the tool by name or add a routing rule and cover it in [the routing tests](tests/test_routing.py).
