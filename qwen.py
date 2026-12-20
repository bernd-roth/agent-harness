"""Small OpenAI-compatible client for the existing llama.cpp service."""

import http.client
import json
import socket
from contextlib import closing
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit


LLM = Path.home() / "llm"
MODEL = "Qwen3-Coder-Next"


class Qwen:
    def __init__(self, *, key_file=LLM / "api.key", api_key=None, base_url=None,
                 socket_path=LLM / "qwen.sock", model=MODEL, timeout=900, trace=None):
        self.key = api_key if api_key is not None else key_file.read_text(encoding="utf-8").strip()
        if not self.key or not self.key.isascii() or any(c.isspace() for c in self.key):
            raise ValueError(f"Expected one API key in {key_file}")
        self.socket_path = socket_path
        self.model = model
        self.timeout = timeout
        self.trace = trace
        self.url = urlsplit(base_url) if base_url else None
        if self.url and (self.url.scheme not in ("http", "https") or
                         not self.url.hostname or self.url.username is not None or
                         self.url.query or self.url.fragment):
            raise ValueError("Expected an API base URL like http://qwen.example.com:8080/v1")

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
                "Check systemctl --user status qwen on the server."
            ) from exc
        connection.sock = sock
        return connection

    def complete(self, messages, tools):
        payload = {
            "model": self.model, "messages": messages, "stream": False,
            "max_tokens": 2048, "temperature": 0.2,
        }
        if tools:
            payload["tools"] = tools
        prefix = self.url.path.rstrip("/") if self.url else "/v1"
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        start = monotonic()
        try:
            with closing(self._connection()) as conn:
                conn.request("POST", prefix + "/chat/completions",
                             json.dumps(payload).encode(), headers)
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
        if self.trace:
            usage = result.get("usage")
            tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
            count = f", {tokens} input tokens" if type(tokens) is int else ""
            self.trace(f"Qwen: {monotonic() - start:.1f}s{count}")
        return message
