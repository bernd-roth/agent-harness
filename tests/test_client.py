"""Use real HTTP serialization, with the sockets replaced by in-memory responses."""

import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from harness import Agent
from qwen import MODEL, Qwen
from workspace import Workspace


MAIN = Path(__file__).resolve().parents[1] / "__main__.py"


def reply(message, status=200, finish="stop", **extra):
    body = json.dumps({"choices": [{"message": {"role": "assistant", **message},
                                    "finish_reason": finish}], **extra}).encode()
    headers = f"HTTP/1.1 {status} test\r\nContent-Length: {len(body)}\r\n\r\n".encode()
    sock = Mock()
    sock.makefile.return_value = io.BytesIO(headers + body)
    return sock


def request(sock):
    wire = b"".join(call.args[0] for call in sock.sendall.call_args_list)
    headers, body = wire.split(b"\r\n\r\n")
    return headers, json.loads(body)


class ClientTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.key = Path(directory.name) / "api.key"
        self.key.write_text("test-key\n", encoding="utf-8")

    def test_check_runs_cli_through_tool_round_trip(self):
        first = reply({"content": None, "tool_calls": [
            {"id": "read1", "type": "function",
             "function": {"name": "read_file", "arguments": '{"path":"check.txt"}'}},
        ]}, finish="tool_calls")
        second = reply({"content": "ab12cd34"})
        argv = ["agent", "--key-file", str(self.key), "--check"]
        with (patch("qwen.socket.socket", side_effect=[first, second]),
              patch("secrets.token_hex", return_value="ab12cd34"),
              patch.object(sys, "argv", argv),
              patch("sys.stderr", new_callable=io.StringIO) as stderr,
              patch("sys.stdout", new_callable=io.StringIO) as stdout):
            runpy.run_path(str(MAIN), run_name="__main__")
        self.assertIn("passed", stdout.getvalue())
        self.assertNotIn("test-key", stdout.getvalue() + stderr.getvalue())
        first.connect.assert_called_once_with(str(Path.home() / "llm/qwen4.sock"))
        headers, body = request(first)
        self.assertIn(b"POST /v1/chat/completions HTTP/1.1", headers)
        self.assertIn(b"Authorization: Bearer test-key", headers)
        self.assertEqual(body["model"], MODEL)
        self.assertEqual(body["tools"][0]["function"]["name"], "read_file")
        self.assertNotIn("ab12cd34", str(body))
        _, follow_up = request(second)
        self.assertEqual(follow_up["messages"][-1],
                         {"role": "tool", "content": "1: ab12cd34", "tool_call_id": "read1"})

    def test_explicit_qwen3_keeps_its_own_local_socket(self):
        client = Qwen(key_file=self.key, model="Qwen3-Coder-Next")
        self.assertEqual(client.socket_path, Path.home() / "llm/qwen.sock")

    def test_lan_client_and_plain_chat(self):
        sock = reply({"content": "Hi"})
        client = Qwen(key_file=self.key, base_url="http://qwen.example.com:8080/v1/")
        with patch("socket.create_connection", return_value=sock) as connect:
            answer = client.complete([{"role": "user", "content": "Hello"}], [])
        self.assertEqual(answer["content"], "Hi")
        self.assertEqual(connect.call_args.args[0], ("qwen.example.com", 8080))
        headers, body = request(sock)
        self.assertIn(b"POST /v1/chat/completions HTTP/1.1", headers)
        self.assertNotIn("tools", body)

    def test_direct_read_wire_format_without_tool_definitions(self):
        project = self.key.parent
        (project / "settings.gradle.kts").write_text('include(":app")')
        sock = reply({"content": "The project has an app module."})
        agent = Agent(Qwen(key_file=self.key), Workspace(project).tools())
        with patch("qwen.socket.socket", return_value=sock) as connect:
            agent.ask("Read settings.gradle.kts and explain what it does.")
        connect.assert_called_once()
        _, body = request(sock)
        self.assertNotIn("tools", body)
        messages = body["messages"]
        call, = messages[-2]["tool_calls"]
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "settings.gradle.kts"})
        self.assertEqual(messages[-1], {"role": "tool", "tool_call_id": call["id"],
                                        "content": '1: include(":app")'})

    def test_trace_has_metrics_without_prompt_or_response(self):
        events = []
        client = Qwen(key_file=self.key, trace=events.append)
        sock = reply({"content": "private reply"}, usage={"prompt_tokens": 25})
        with (patch("qwen.socket.socket", return_value=sock),
              patch("qwen.monotonic", side_effect=[10, 15.5])):
            client.complete([{"role": "user", "content": "private prompt"}], [])
        self.assertEqual(events, ["Qwen: 5.5s, 25 input tokens"])

    def test_http_and_generation_errors(self):
        client = Qwen(key_file=self.key)
        for sock, error in [(reply({}, 401), "401"), (reply({}, 503), "503"),
                            (reply({}, finish="length"), "token limit")]:
            with patch("qwen.socket.socket", return_value=sock), self.assertRaisesRegex(RuntimeError, error):
                client.complete([], [])

    def test_missing_socket_explains_how_to_check_service(self):
        sock = Mock()
        sock.connect.side_effect = FileNotFoundError()
        with patch("qwen.socket.socket", return_value=sock), self.assertRaisesRegex(RuntimeError, "systemctl"):
            Qwen(key_file=self.key).complete([], [])
        sock.close.assert_called_once()

    def test_cli_rejects_noninteractive_edits_and_implicit_remote_keys(self):
        for options in (["--edit", "-w", "."], ["--base-url", "http://example.test/v1"]):
            with (patch.object(sys, "argv", ["agent", *options]),
                  patch("sys.stdin", io.StringIO("yes\n")),
                  patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as exc):
                runpy.run_path(str(MAIN), run_name="__main__")
            self.assertEqual(exc.exception.code, 2)
