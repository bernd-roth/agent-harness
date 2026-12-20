"""Use the Python harness from Continue's Chat view on the Android Studio machine."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import secrets
import time

from continue_config import (AGENT_ID, HOST, PORT, TITLE, UPSTREAM, find_upstream_key,
                             install, original_and_token, read_config, restore)
from harness import Agent
from qwen import Qwen
from workspace import Workspace


def ask(model, tools, trace, request):
    if request.get("model") != AGENT_ID:
        raise ValueError(f"Select {TITLE} in Continue.")
    if request.get("tools") or request.get("functions"):
        raise ValueError("Select Chat mode. The Python agent manages its own tools.")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a conversation.")
    history = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Invalid message.")
        role = message.get("role")
        if role in ("system", "developer"):
            # The Python harness owns the system prompt and tool descriptions.
            continue
        if role not in ("user", "assistant") or message.get("tool_calls"):
            raise ValueError("Start a fresh Chat when switching agents.")
        content = message.get("content")
        if isinstance(content, list):
            if any(not isinstance(p, dict) or p.get("type") != "text" or
                   not isinstance(p.get("text"), str) for p in content):
                raise ValueError("Only text context is supported.")
            content = "\n".join(p["text"] for p in content)
        if not isinstance(content, str):
            raise ValueError("Expected text in each message.")
        history.append({"role": role, "content": content})
    if not history or history[-1]["role"] != "user":
        raise ValueError("Expected a final user message.")
    # Continue provides the transcript. Never mix two IDE conversations.
    agent = Agent(model, tools, trace=trace)
    agent.history = history[-9:-1]
    return agent.ask(history[-1]["content"])


class ContinueHandler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass  # Keep request details out of terminal logs.

    def send(self, status, body, mime="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        token = self.headers.get("Authorization", "")
        if not secrets.compare_digest(token.encode(), self.server.authorization):
            self.send(401, {"error": {"message": "Invalid local agent key."}})
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        if self.path == "/v1/models":
            self.send(200, {"object": "list", "data": [{"id": AGENT_ID, "object": "model"}]})
        else:
            self.send(404, {"error": {"message": "Unknown endpoint."}})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/v1/chat/completions":
            return self.send(404, {"error": {"message": "Unknown endpoint."}})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("Expected a request of at most 1 MiB.")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Expected a JSON object.")
            answer = ask(self.server.model, self.server.tools, self.server.trace, request)
        except (ValueError, RecursionError) as exc:
            return self.send(400, {"error": {"message": str(exc)}})
        except RuntimeError as exc:
            return self.send(502, {"error": {"message": str(exc)}})
        common = {"id": "chatcmpl-" + secrets.token_hex(8), "model": AGENT_ID,
                  "created": int(time.time())}
        message = {"role": "assistant", "content": answer}
        if not request.get("stream"):
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            return self.send(200, {**common, "object": "chat.completion", "choices": [choice]})
        # Complete the local tool loop before returning the final answer as SSE.
        events = []
        for delta, reason in [({"role": "assistant"}, None), ({"content": answer}, None), ({}, "stop")]:
            choice = {"index": 0, "delta": delta, "finish_reason": reason}
            chunk = {**common, "object": "chat.completion.chunk", "choices": [choice]}
            events.append("data: " + json.dumps(chunk) + "\n\n")
        self.send(200, "".join(events) + "data: [DONE]\n\n", "text/event-stream")


def run_bridge(args, trace, approve):
    config = Path.home() / ".continue" / "config.yaml"
    if args.restore_continue:
        backup = restore(config)
        if backup:
            print(f"Removed the Python entry. Previous config saved in {backup}")
        else:
            print("No Python entry installed.")
        return

    current = read_config(config)
    original, existing = original_and_token(current)
    token = existing or secrets.token_hex(32)
    private = [config]
    if args.key_file:
        key_file = args.key_file.expanduser()
        private.append(key_file)
        model = Qwen(base_url=UPSTREAM, key_file=key_file, trace=trace)
    else:
        model = Qwen(base_url=UPSTREAM, api_key=find_upstream_key(original), trace=trace)
    workspace = Workspace(args.workspace, approve if args.edit else None, private_files=private)

    # Bind first. A port conflict must leave the working Continue config untouched.
    with HTTPServer((HOST, PORT), ContinueHandler) as server:
        server.authorization = f"Bearer {token}".encode()
        server.model = model
        server.tools = workspace.tools()
        server.trace = trace
        if not existing:
            backup = install(config, current, token)
            print(f"Verified backup in {backup}")
        trace(f"Serving {workspace.root} on {HOST}:{PORT} ({'review edits' if args.edit else 'read only'})")
        print(f"Choose {TITLE} in Chat mode, or {model.model} in Agent mode.")
        print("Leave this terminal open. Ctrl+C stops the Python agent.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nPython agent stopped. The original Continue model remains available.")
