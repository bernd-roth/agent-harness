"""Exercise the server-side HTTP observer using synthetic, local traffic."""

import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

from continue_config import CONTEXT
from server import qwen4
from server.serve import Listener, relay

try:
    from server.server_debug import ServerLog
except ModuleNotFoundError as exc:
    if exc.name != "h11":
        raise
    ServerLog = None


KEY = "a" * 64
RID = "1234abcd1234abcd"


def request(body, key=KEY, rid=RID, endpoint="/v1/chat/completions"):
    data = json.dumps(body).encode()
    return (f"POST {endpoint} HTTP/1.1\r\nHost: localhost\r\n"
            f"Authorization: Bearer {key}\r\nX-Request-ID: {rid}\r\n"
            f"Content-Length: {len(data)}\r\n\r\n").encode() + data


def response(body, code=200):
    data = json.dumps(body).encode()
    return (f"HTTP/1.1 {code} Reply\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\n\r\n").encode() + data


class ServerConfigTests(unittest.TestCase):
    def test_server_context_matches_continue(self):
        args = qwen4.command()
        self.assertEqual(CONTEXT, 32768)
        self.assertEqual(args[args.index("--ctx-size") + 1], str(CONTEXT))
        self.assertEqual(args[args.index("--batch-size") + 1], "32")

    def test_only_allowed_clients(self):
        with patch("server.serve.CLIENTS", ("127.0.0.1",)):
            self.assertTrue(Listener.verify_request(None, None, ("127.0.0.1", 1234)))
            self.assertFalse(Listener.verify_request(None, None, ("192.0.2.5", 1234)))

    def test_logging_is_optional(self):
        with patch.dict(os.environ, QWEN4_DEBUG_LOG="0"):
            self.assertIsNone(qwen4.debug_logger(KEY))


@unittest.skipIf(ServerLog is None, "Install server/requirements.txt for HTTP tracing tests")
class ServerLogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "private" / "debug.jsonl"
        self.log = ServerLog(self.path, KEY, self.fail)
        self.observer = self.log.observe("local")

    def records(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_fragmented_keep_alive_messages_are_paired_and_private(self):
        answer = {"choices": [{"message": {"content": "16"}}], "usage": {"prompt_tokens": 15},
                  "timings": {"prompt_ms": 3.4}}
        for rid in (RID, "untrusted-value"):
            for incoming, blob in [(True, request({"prompt": "Hi", "api_key": "fake"}, rid=rid)),
                                   (False, response(answer))]:
                for byte in blob:
                    self.observer.feed(incoming, bytes([byte]))
        first, reply, other, last = self.records()
        self.assertEqual(first["request_id"], RID)
        self.assertEqual(reply["request_id"], RID)
        self.assertEqual(reply["body"], answer)
        self.assertEqual(first["body"]["api_key"], "[redacted]")
        self.assertEqual(first["client"], "local")
        self.assertEqual(last["request_id"], other["request_id"])
        self.assertNotEqual(last["request_id"], RID)
        for secret in (KEY, "untrusted-value", "fake", "Authorization"):
            self.assertNotIn(secret, self.path.read_text())

    def test_rejected_credentials_and_other_routes_never_record_bodies(self):
        for wire in (request({"prompt": "secret"}, key="bad"),
                     request({"prompt": "secret"}, endpoint="/other")):
            self.observer.feed(True, wire)
            self.observer.feed(False, response({}, 401))
        self.assertFalse(self.path.exists())
        self.observer.feed(True, request({"prompt": "valid"}))
        self.observer.feed(False, response({"error": "failed"}, 503))
        self.assertEqual([r["event"] for r in self.records()], ["server_request", "error"])
        self.assertEqual(self.records()[-1]["status"], 503)

    def test_chunked_stream_combines_tool_arguments_and_masks_split_key(self):
        self.observer.feed(True, request({"stream": True}))
        self.observer.feed(False, b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
                           b"Content-Type: text/event-stream; charset=utf-8\r\n\r\n")
        for text, args in [(KEY[:20], '{"path":'), (KEY[20:], '"Example.kt"}')]:
            delta = {"content": text, "tool_calls": [{"index": 0, "function": {"arguments": args}}]}
            line = b"data: " + json.dumps({"choices": [{"delta": delta}]}).encode() + b"\n\n"
            for part in (line[:11], line[11:]):
                self.observer.feed(False, b"%x\r\n" % len(part) + part + b"\r\n")
        self.observer.feed(False, b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
        reply = self.records()[-1]
        self.assertTrue(reply["stream"])
        message = reply["body"]["choices"][0]["message"]
        self.assertEqual(message["content"], "[redacted]")
        self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]),
                         {"path": "Example.kt"})

    def test_bounded_capture_preserves_timing_and_cancellation(self):
        with patch("server.server_debug.MAX_BODY", 32):
            self.observer.feed(True, request({"prompt": "a" * 100}))
        self.observer.finish("client_closed")
        start, end = self.records()
        self.assertIn("omitted", start)
        self.assertEqual(end["event"], "cancelled")
        self.assertEqual(end["request_id"], start["request_id"])
        self.assertGreaterEqual(end["elapsed_ms"], start["elapsed_ms"])

    def test_relay_does_not_change_or_defer_bytes_even_on_observer_failure(self):
        client, front = socket.socketpair()
        back, engine = socket.socketpair()
        for sock in (client, front, back, engine):
            sock.settimeout(2)
            self.addCleanup(sock.close)
        worker = threading.Thread(target=relay, args=(front, back, self.observer), daemon=True)
        worker.start()
        data = request({"stream": True})
        client.sendall(data)
        self.assertEqual(engine.recv(4096), data)
        for fragment in (b"HTTP/1.1 ", b"invalid\r\n\r\n", b"payload"):
            engine.sendall(fragment)
            self.assertEqual(client.recv(4096), fragment)
        client.shutdown(socket.SHUT_WR)
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(self.records()[-1]["reason"], "observation_failed")
