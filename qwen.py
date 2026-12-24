"""Small OpenAI-compatible client for the existing llama.cpp service."""

import http.client
import json
import select
import socket
import threading
from contextlib import closing, contextmanager
from copy import copy
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit


LLM = Path.home() / "llm"
MODEL = "Qwen4-35B-A3B"


class ClientDisconnected(Exception):
    """Continue stopped waiting for this request."""


def disconnected(client):
    # Only check after consuming the HTTP request body. Never consume a byte
    # of another request on a persistent connection.
    try:
        return bool(select.select([client], [], [], 0)[0]) and not client.recv(1, socket.MSG_PEEK)
    except (OSError, ValueError):
        return True


@contextmanager
def cancel_on_disconnect(client, upstream):
    """Release the inference slot even while Qwen is still reading the prompt."""
    if client is None:
        yield
        return
    done = threading.Event()
    cancelled = threading.Event()

    def watch():
        while not done.wait(0.1):
            if disconnected(client):
                cancelled.set()
                try:
                    upstream.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # The upstream response may have just finished.
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join()
        if cancelled.is_set():
            raise ClientDisconnected() from None


class Qwen:
    def __init__(self, *, key_file=LLM / "api.key", api_key=None, base_url=None,
                 socket_path=None, model=MODEL, timeout=900, trace=None,
                 max_tokens=2048):
        self.key = api_key if api_key is not None else key_file.read_text(encoding="utf-8").strip()
        if not self.key or not self.key.isascii() or any(c.isspace() for c in self.key):
            raise ValueError(f"Expected one API key in {key_file}")
        self.service = "qwen4" if model == MODEL else "qwen"
        self.socket_path = socket_path or LLM / f"{self.service}.sock"
        self.model = model
        self.timeout = timeout
        self.trace = trace
        self.max_tokens = max_tokens
        self.client = None
        self.debug = None
        self.url = urlsplit(base_url) if base_url else None
        if self.url and (self.url.scheme not in ("http", "https") or
                         not self.url.hostname or self.url.username is not None or
                         self.url.query or self.url.fragment):
            raise ValueError("Expected an API base URL like http://qwen.example.com:8080/v1")

    def for_client(self, client, *, debug=None):
        """Bind cancellation to one request without sharing sockets between IDE windows."""
        model = copy(self)
        model.client = client
        model.debug = debug
        return model

    def _connection(self):
        if self.url:
            cls = (http.client.HTTPSConnection if self.url.scheme == "https"
                   else http.client.HTTPConnection)
            return cls(self.url.hostname, self.url.port, timeout=self.timeout)

        connection = http.client.HTTPConnection("localhost", timeout=self.timeout)
        sock = socket.socket(socket.AF_UNIX)
        try:
            sock.settimeout(self.timeout)
            sock.connect(str(self.socket_path))
        except OSError as exc:
            sock.close()
            raise RuntimeError(
                f"Cannot connect to {self.socket_path} ({exc}). "
                f"Check systemctl --user status {self.service} on the server."
            ) from exc
        connection.sock = sock
        return connection

    def complete(self, messages, tools, *, options=None):
        if self.client is not None and disconnected(self.client):
            raise ClientDisconnected()
        payload = {
            "model": self.model, "messages": messages, "stream": False,
            "max_tokens": self.max_tokens, "temperature": 0.2,
        }
        if options:
            limit = options.get("max_tokens")
            if type(limit) is int and limit > 0:
                payload["max_tokens"] = min(limit, self.max_tokens)
            for name in ("stop", "temperature", "top_p"):
                if options.get(name) is not None:
                    payload[name] = options[name]
        if tools:
            payload["tools"] = tools
        prefix = self.url.path.rstrip("/") if self.url else "/v1"
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        if self.debug:
            request_id = getattr(self.debug, "request_id", None)
            if isinstance(request_id, str):
                headers["X-Request-ID"] = request_id
            self.debug("qwen_request", endpoint=prefix + "/chat/completions", body=payload)
        start = monotonic()
        try:
            with closing(self._connection()) as conn:
                conn.request("POST", prefix + "/chat/completions",
                             json.dumps(payload).encode(), headers)
                with cancel_on_disconnect(self.client, conn.sock):
                    response = conn.getresponse()
                    body = response.read()
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"Qwen request failed ({exc})") from exc
        if response.status != 200:
            hint = {
                400: "Check the request or use /reset for a fresh context.",
                401: "Check the API key file.",
                403: "Check the API key and allowed client address.",
                404: "Check the model and API base URL.",
                503: "The model may still be loading.",
            }.get(response.status, "Check the llama.cpp service log.")
            raise RuntimeError(f"Qwen returned HTTP {response.status}. {hint}")
        try:
            result = json.loads(body)
            choice = result["choices"][0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("Qwen reached the token limit. Try a smaller task or /reset.")
            message = choice["message"]
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise ValueError
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise RuntimeError("Invalid chat completion from Qwen.") from exc
        usage = result.get("usage")
        if self.debug:
            self.debug("qwen_result", status=response.status, usage=usage,
                       finish_reason=choice.get("finish_reason"),
                       duration_ms=round((monotonic() - start) * 1000))
        if self.trace:
            tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
            count = f", {tokens} input tokens" if type(tokens) is int else ""
            self.trace(f"Qwen: {monotonic() - start:.1f}s{count}")
        return message
