"""Passively inspect forwarded HTTP messages without changing the proxy's bytes."""

import json
import secrets
from time import monotonic

import h11

from debug_log import DebugLog


ENDPOINTS = {b"/v1/chat/completions", b"/v1/completions"}
MAX_BODY = 4 * 1024 * 1024


def stream_result(data):
    """Reassemble model output before redaction so split credentials are masked."""
    choices = {}
    result = {}
    for line in data.splitlines():
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        if not payload:
            continue
        part = json.loads(payload)
        for key in ("id", "model", "usage", "timings", "error"):
            if part.get(key) is not None:
                result[key] = part[key]
        for item in part.get("choices", []):
            index = item.get("index", 0)
            choice = choices.setdefault(index, {"index": index})
            if item.get("finish_reason"):
                choice["finish_reason"] = item["finish_reason"]
            if "text" in item:
                choice["text"] = choice.get("text", "") + (item["text"] or "")
            delta = item.get("delta")
            if not delta:
                continue
            message = choice.setdefault("message", {"role": "assistant", "content": ""})
            message["content"] += delta.get("content") or ""
            for call in delta.get("tool_calls", []):
                calls = message.setdefault("tool_calls", {})
                tool = calls.setdefault(call.get("index", 0), {"type": "function", "function": {}})
                if call.get("id"):
                    tool["id"] = call["id"]
                for field, fragment in call.get("function", {}).items():
                    tool["function"][field] = tool["function"].get(field, "") + (fragment or "")
    result["choices"] = list(choices.values())
    for choice in result["choices"]:
        message = choice.get("message", {})
        if "tool_calls" in message:
            message["tool_calls"] = list(message["tool_calls"].values())
    return result


class ServerLog:
    def __init__(self, path, key, trace):
        self.log = DebugLog(path, (key,), trace)
        self.authorization = ("Bearer " + key).encode()

    def observe(self, peer):
        return Exchange(self, peer)


class Exchange:
    """Keep the request and response parsers in sync across keep-alive cycles."""

    def __init__(self, owner, peer):
        self.owner = owner
        self.peer = peer
        self.server = h11.Connection(h11.SERVER)
        self.client = h11.Connection(h11.CLIENT)
        self.disabled = False
        self.record = None
        self.buffers = {}

    def _begin(self, event):
        path = event.target.split(b"?", 1)[0]
        if event.method != b"POST" or path not in ENDPOINTS:
            return
        auth = [v for k, v in event.headers if k == b"authorization"]
        if len(auth) != 1 or not secrets.compare_digest(auth[0], self.owner.authorization):
            return
        headers = dict(event.headers)
        request_id = headers.get(b"x-request-id", b"").decode("ascii", "replace")
        self.record = self.owner.log.request(request_id)
        self.started = monotonic()
        self.endpoint = path.decode()
        self.buffers = {True: bytearray(), False: bytearray()}

    def _end(self, incoming):
        data = self.buffers.pop(incoming)
        if incoming:
            event = "server_request"
            fields = {"client": self.peer, "endpoint": self.endpoint}
        else:
            event = "server_response" if self.status < 400 else "error"
            fields = {"status": self.status, "first_byte_ms": self.first_byte_ms,
                      "stream": self.streaming}
        if data is None:
            fields["omitted"] = "body larger than 4 MiB"
        else:
            try:
                fields["body"] = (stream_result(data) if not incoming and self.streaming
                                  else json.loads(data))
            except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
                fields["omitted"] = "unrecognized body"
        self.record(event, **fields)
        if not incoming:
            self.record = None
            self.buffers.clear()

    def _event(self, incoming, event):
        if isinstance(event, h11.Request):
            self._begin(event)
        elif self.record:
            if isinstance(event, h11.Response):
                self.status = event.status_code
                self.first_byte_ms = round((monotonic() - self.started) * 1000)
                mime = dict(event.headers).get(b"content-type", b"")
                self.streaming = mime.lower().startswith(b"text/event-stream")
            elif isinstance(event, h11.Data):
                buf = self.buffers[incoming]
                if buf is not None:
                    if len(buf) + len(event.data) <= MAX_BODY:
                        buf.extend(event.data)
                    else:
                        self.buffers[incoming] = None
            elif isinstance(event, h11.EndOfMessage):
                self._end(incoming)

    def feed(self, incoming, data):
        if self.disabled:
            return
        try:
            source, mirror = ((self.server, self.client) if incoming else (self.client, self.server))
            source.receive_data(data)
            while True:
                event = source.next_event()
                if event is h11.NEED_DATA or event is h11.PAUSED or isinstance(event, h11.ConnectionClosed):
                    break
                self._event(incoming, event)
                # Only advance the mirror parser. The actual relay sends the
                # original bytes before calling feed, including streamed tokens.
                mirror.send(event)
                if source.our_state is h11.DONE and source.their_state is h11.DONE:
                    self.server.start_next_cycle()
                    self.client.start_next_cycle()
                    source, mirror = self.server, self.client
        except Exception:
            # Parsing is optional. Do not log exceptions that might contain headers.
            self.disabled = True
            self.finish("observation_failed")

    def finish(self, reason):
        if not self.record:
            return
        if reason == "backend_closed" and not self.disabled:
            self.feed(False, b"")
        if self.record:
            self.record("cancelled" if reason == "client_closed" else "error", reason=reason)
            self.record = None
            self.buffers.clear()
