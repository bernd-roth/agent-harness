"""Serve either IDE-managed workspaces or a single local workspace to Continue."""

from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import sys
import time

from continue_config import (AGENT_ID, HOST, PORT, TITLE, UPSTREAM, find_upstream_key, ide_title,
                             install, original_and_token, read_config, restore)
from debug_log import DebugLog
from harness import Agent
from qwen import MODEL, Qwen, ClientDisconnected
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
    debug = None

    def handle(self):
        try:
            super().handle()
        except (ClientDisconnected, BrokenPipeError, ConnectionResetError):
            if self.debug:
                self.debug("cancelled", reason="Continue disconnected")
            if self.server.trace:
                self.server.trace("Continue disconnected. Request cancelled.")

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
        self.debug = None
        if not self.authorized():
            return
        ide = getattr(self.server, "ide_mode", False)
        completion = ide and self.path == "/v1/completions"
        if not completion and self.path != "/v1/chat/completions":
            return self.send(404, {"error": {"message": "Unknown endpoint."}})
        log = getattr(self.server, "debug_log", None)
        if log:
            self.debug = log.request()
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("Expected a request of at most 1 MiB.")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Expected a JSON object.")
            if self.debug:
                self.debug("continue_request", endpoint=self.path, body=request)
            model = self.server.model
            if isinstance(model, Qwen):
                model = model.for_client(self.connection, debug=self.debug)
            if ide:
                if request.get("model") != AGENT_ID:
                    raise ValueError("Select the Python agent in Continue.")
                if completion:
                    # Some Edit and Apply requests arrive as a single text prompt.
                    if not isinstance(request.get("prompt"), str):
                        raise ValueError("Expected a text prompt.")
                    request["messages"] = [{"role": "user", "content": request["prompt"]}]
                    request["tools"] = []
                agent = Agent(model, trace=self.server.trace)
                message = agent.ide_step(request, debug=self.debug)
            else:
                answer = ask(model, self.server.tools, self.server.trace, request)
                message = {"role": "assistant", "content": answer}
        except (ValueError, RecursionError) as exc:
            if self.debug:
                self.debug("error", status=400, message=str(exc))
            return self.send(400, {"error": {"message": str(exc)}})
        except RuntimeError as exc:
            if self.debug:
                self.debug("error", status=502, message=str(exc))
            return self.send(502, {"error": {"message": str(exc)}})
        self.reply(request, message, completion)
        if self.debug:
            self.debug("continue_response", status=200, message=message)

    def reply(self, request, message, completion):
        common = {"id": "chatcmpl-" + secrets.token_hex(8), "model": AGENT_ID,
                  "created": int(time.time())}
        if completion:
            response = {**common, "object": "text_completion", "choices": [
                {"index": 0, "text": message["content"], "finish_reason": "stop"}]}
            if request.get("stream"):
                return self.send(200, f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n",
                                 "text/event-stream")
            return self.send(200, response)
        calls = message.get("tool_calls", [])
        finish = "tool_calls" if calls else "stop"
        if not request.get("stream"):
            choice = {"index": 0, "message": message, "finish_reason": finish}
            return self.send(200, {**common, "object": "chat.completion", "choices": [choice]})
        deltas = [{"role": "assistant"}]
        if message["content"]:
            deltas.append({"content": message["content"]})
        for i, call in enumerate(calls):
            deltas.append({"tool_calls": [{"index": i, **call}]})
        events = []
        for delta in [*deltas, {}]:
            choice = {"index": 0, "delta": delta, "finish_reason": None if delta else finish}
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
    model_id = getattr(args, "model", MODEL)
    ide_mode = args.workspace is None
    settings = dict(base_url=UPSTREAM, model=model_id, trace=trace, max_tokens=4096 if ide_mode else 2048)
    private = [config]
    if args.key_file:
        key_file = args.key_file.expanduser()
        private.append(key_file)
        model = Qwen(key_file=key_file, **settings)
    else:
        model = Qwen(api_key=find_upstream_key(original, model_id), **settings)
    debug_log = None
    if getattr(args, "debug_log", False):
        path = Path.home() / ".local" / "state" / "qwen-agent" / "debug.jsonl"
        debug_log = DebugLog(path, (token, model.key), trace)
        private.append(path)
    if not ide_mode:
        workspace = Workspace(args.workspace, approve if args.edit else None, private_files=private)

    # Bind first. A port conflict must leave the working Continue config untouched.
    # A slow model call must not prevent another IDE window from connecting.
    # Fixed workspaces keep terminal edit approvals serialized.
    server_type = ThreadingHTTPServer if ide_mode else HTTPServer
    with server_type((HOST, PORT), ContinueHandler) as server:
        server.authorization = f"Bearer {token}".encode()
        server.model = model
        server.ide_mode = ide_mode
        server.tools = [] if ide_mode else workspace.tools()
        server.trace = trace
        server.debug_log = debug_log
        backup = install(config, current, token, model_id if ide_mode else None)
        if backup:
            print(f"Verified backup in {backup}")
        if debug_log:
            trace(f"Private request logging enabled at {debug_log.path}")
        if ide_mode:
            trace(f"Serving {ide_title(model_id)} on {HOST}:{PORT} with Continue's project tools")
        else:
            trace(f"Serving {workspace.root} on {HOST}:{PORT} ({'review edits' if args.edit else 'read only'})")
            print(f"Choose {TITLE} in Chat mode, or {model.model} in Agent mode.")
        if sys.stdout.isatty():
            print("Leave this terminal open. Ctrl+C stops the Python agent.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nPython agent stopped.")
