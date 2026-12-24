# Qwen4 server

Run **Qwen4-35B-A3B** on a Linux model host from the same checkout as the [Python agent](../README.md). Skip this setup if you already have a compatible chat completions endpoint.

| File | Responsibility |
| --- | --- |
| [qwen4.py](qwen4.py) | Starts and monitors llama.cpp, binds port 8081 and provides the local Unix socket. Run it as `python -m server.qwen4` from the repository root. |
| [serve.py](serve.py) | Reads server settings, validates the key, checks client IP addresses and relays the original HTTP bytes. |
| [server_debug.py](server_debug.py) | Optionally parses authenticated requests and responses with `h11` for logging. |
| [../debug_log.py](../debug_log.py) | Writes private, rotating JSON Lines logs for the server and bridge. |
| [../qwen.py](../qwen.py) | Sends requests from the terminal or bridge. This client stays on the agent side. |

The launcher uses a 32,768-token context, four CPU threads, one inference slot and 32-token prompt batches. Reasoning is off. After five idle minutes the engine can unload the model, so the first reply may take longer. Requests from multiple IDE windows share the slot. When Continue disconnects, the bridge closes its upstream connection. The engine can finish the current batch before releasing the slot.

## Run from the repository root

Use Python 3.10 or later. The launcher expects these files under `~/llm`. It does not download the engine or model. Keep the installation files outside the checkout.

| Path under `QWEN_HOME` | Required contents |
| --- | --- |
| `api.key` | Private key file containing 64 lowercase hexadecimal characters, mode `0600` |
| `llama-b13368/llama-server` | Executable llama.cpp build with its supporting libraries |
| `models/` | All three GGUF shards named `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` through `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` |

For a new checkout with Python's venv and pip installed, create the environment and run the offline suite. The [pinned dependency](requirements.txt) enables HTTP tracing and its tests.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r server/requirements.txt
.venv/bin/python -m unittest -v
```

For a foreground launch, run the module below. Use only one instance per host. If the user service is running, go straight to the health check.

```sh
.venv/bin/python -B -m server.qwen4
```

In a second terminal on the model host, check the default Unix socket. A ready server returns `{"status":"ok"}`. The [agent's live check](../README.md#try-it-locally) also exercises authentication, inference and tool use.

```sh
curl --fail --silent --show-error --unix-socket "$HOME/llm/qwen4.sock" http://localhost/health
```

## Connect the bridge

The default API base is `http://127.0.0.1:8081/v1`. For a separate IDE machine, set the server address and allowlist on the model host. Set `QWEN_AGENT_UPSTREAM` on the **IDE machine** to the corresponding URL including `/v1`. Give the bridge a private copy of `api.key` as described in the [Continue setup](../README.md#first-setup-on-the-ide-machine).

| Server environment variable | Default | Meaning |
| --- | --- | --- |
| `QWEN_HOME` | `~/llm` | Directory containing the key, model, runtime and sockets. Use an absolute path in a service. |
| `QWEN_SERVER` | `127.0.0.1` | Local IPv4 address to bind on port 8081. |
| `QWEN_CLIENTS` | `127.0.0.1` | Comma-separated list of allowed TCP client IPv4 addresses. |
| `QWEN4_DEBUG_LOG` | Off | Set to `1` to enable the [request log](#trace-a-request). |

The listener uses plain HTTP, including for the bearer key. Use a trusted private network or a protected connection. Changing `QWEN_HOME` affects the server only. The terminal client still defaults to `~/llm/qwen4.sock` and `~/llm/api.key`. For a custom location, use the HTTP endpoint with `--base-url` and `--key-file`.

## Run as a Linux user service

Stop any foreground instance first. For a new installation, adapt [qwen4.service.example](qwen4.service.example) and install it as `~/.config/systemd/user/qwen4.service`. The example assumes the checkout is at `~/llm/agent`. If it is elsewhere, change both `WorkingDirectory` and `ExecStart`.

To keep host settings separate, put the variables you want to override in `~/.config/qwen4/server.env`, one `NAME=value` per line. Create `~/.config/systemd/user/qwen4.service.d/10-local.conf` with the following contents if using this file.

```ini
[Service]
EnvironmentFile=%h/.config/qwen4/server.env
```

Start the service and check the journal for the listening address.

```sh
systemctl --user daemon-reload
systemctl --user enable --now qwen4
journalctl --user -u qwen4 -n 30
```

## Update the server

Update the checkout that the service uses. If `server/requirements.txt` changed, update the dependency in that environment. After editing a unit or drop-in, run `systemctl --user daemon-reload`. For Python or environment file changes, test and restart while idle.

```sh
.venv/bin/python -B -m unittest -q
systemctl --user restart qwen4
systemctl --user is-active qwen4
```

Wait for the socket health check to pass. Server-only changes take effect without rebuilding the workstation archive. If [debug_log.py](../debug_log.py) changed, [update the bridge too](../README.md#update-an-existing-installation).

## Trace a request

Enable `QWEN4_DEBUG_LOG=1` before launch and restart any running service while idle. If `h11` is missing, the server reports that logging is unavailable and continues serving. For live inference progress use `journalctl --user -u qwen4 -f`.

```sh
tail -n 10 -F ~/.local/state/qwen4/debug.jsonl | jq --unbuffered .
```

The observer records authenticated POSTs to `/v1/chat/completions` and `/v1/completions` arriving over TCP or `qwen4.sock`. With logging enabled, `qwen4-engine.sock` is internal to the relay and llama.cpp. Keep clients on `qwen4.sock`.

Match `server_request` and `server_response` to the [bridge log](../README.md#debug-requests) using `request_id`. Direct clients without a valid ID get a server-generated one. The observer combines streamed text and tool calls when the response ends. `first_byte_ms` measures time to the response headers. For a timing summary without prompt contents, use this filter.

```sh
jq 'select(.event == "server_response") |
    {time, request_id, elapsed_ms, first_byte_ms, usage: .body.usage,
     prompt_ms: .body.timings.prompt_ms, tokens_per_second: .body.timings.predicted_per_second}' \
    ~/.local/state/qwen4/debug.jsonl
```

The observer omits headers and bodies over 4 MiB. It masks the server key and common credential fields. Prompts, code and replies can still contain private information. Log directories must be owner-only. Files use mode `0600` and rotate at 10 MiB with three backups. Disabling logging leaves existing files intact.
