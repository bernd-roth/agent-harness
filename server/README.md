# Qwen4 server

The optional Linux launcher runs one Qwen4-35B-A3B instance with a 32,768-token context. It accepts local calls on `~/llm/qwen4.sock` and HTTP requests at `http://127.0.0.1:8081/v1`. The [Python agent](../README.md) can also use an existing compatible server.

## Run from the repository root

The launcher expects an existing installation under `~/llm`. Set `QWEN_HOME` to change this directory. Keep model files and credentials outside the checkout.

| Path relative to that directory | Contents |
| --- | --- |
| `api.key` | Private server key containing 64 lowercase hexadecimal characters |
| `llama-b13368/llama-server` | Compatible llama.cpp executable and its supporting libraries |
| `models/` | All three GGUF shards, starting with `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` |

Use owner-only permissions for the key. Start the server from the repository root. The optional HTTP observer uses h11.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r server/requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python -m server.qwen4
```

By default the listener and client allowlist use loopback. For a trusted private network, set `QWEN_SERVER` to the server's local IPv4 address and `QWEN_CLIENTS` to a comma-separated list of permitted client IPv4 addresses. The listener uses plain HTTP. Use a protected connection when traffic crosses an untrusted network.

For a Linux user service, adapt [qwen4.service.example](qwen4.service.example) to your checkout, virtual environment and addresses. Install it as `~/.config/systemd/user/qwen4.service`, then run `systemctl --user daemon-reload` and `systemctl --user enable --now qwen4`.

## Trace a request

Set `QWEN4_DEBUG_LOG=1` before starting the server to record authenticated chat and text completions. For a user service, change the corresponding environment setting and reload and restart the service while idle. Logging is off by default.

```sh
tail -n 10 -F ~/.local/state/qwen4/debug.jsonl | jq --unbuffered .
```

The server records `server_request` and `server_response` events with the same `request_id`. When the [bridge log](../README.md#debug-requests) is enabled, this ID matches the bridge's `qwen_request`. Direct clients without an ID receive a generated ID in the log. A direct tool call handled by the IDE can bypass the model.

The request contains the prompt and tools received by Qwen. The response includes the assistant message, token counts and model timings when available. Streamed text and tool calls are combined at the end. `first_byte_ms` measures time to the response headers. For live inference progress use `journalctl --user -u qwen4 -f`.

The observer omits HTTP headers and bodies over 4 MiB. It masks the server key and common credential fields. Prompts, source code and replies can still contain private information. The log directory is owner-only. Files use mode `0600` and rotate at 10 MiB with three backups. Disabling logging leaves existing files intact.
