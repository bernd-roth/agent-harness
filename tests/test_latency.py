"""Regression tests for idle IDE connections, cancelled inference and tool overhead."""

from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import unittest
from unittest.mock import Mock, patch

from continue_bridge import ContinueHandler
from continue_config import AGENT_ID
from harness import Agent
from qwen import ClientDisconnected, Qwen


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.complete.return_value = {"content": "16"}
        self.agent = Agent(self.model)
        self.tools = [{"type": "function", "function": {"name": name}} for name in
                      ("read_file", "file_glob_search", "view_diff", "read_currently_open_file",
                       "ls", "fetch_url_content", "read_skill", "grep_search", "edit_existing_file")]

    def test_self_contained_math_uses_qwen_without_schemas_in_every_mode(self):
        for mode in ("Chat", "Plan", "Agent"):
            for prompt in ("What is 4*4?", "Calculate (8 + 4) / 3", "7 × 6", "What's 17-5?"):
                with self.subTest(mode=mode, prompt=prompt):
                    system = {"role": "system", "content": mode + " mode. Be concise."}
                    user = {"role": "user", "content": prompt}
                    messages = [system, {"role": "user", "content": "Read Main.kt"},
                                {"role": "assistant", "content": "old result " * 400}, user]
                    count = self.model.complete.call_count
                    self.agent.ide_step({"messages": messages, "tools": self.tools if mode != "Chat" else []})
                    self.assertEqual(self.model.complete.call_count, count + 1)
                    self.assertEqual(self.model.complete.call_args.args, ([system, user], []))
                    self.assertEqual(len(messages), 4)

    def test_simple_questions_and_project_actions(self):
        for prompt, expected in [
            ("What is a Kotlin coroutine?", set()),
            ("What is the minSdk in app/build.gradle.kts?", {"read_file"}),
            ("Find all usages of MainActivity", {"grep_search"}),
            ("Edit Example.kt", {"edit_existing_file"}),
            ("[tools=ls] What is 4*4?", {"ls"}),
        ]:
            with self.subTest(prompt=prompt):
                self.agent.ide_step({"messages": [{"role": "user", "content": prompt}], "tools": self.tools})
                offered = {t["function"]["name"] for t in self.model.complete.call_args.args[1]}
                if expected:
                    self.assertTrue(expected <= offered)
                else:
                    self.assertEqual(offered, set())

    def test_context_dependent_follow_up_keeps_history(self):
        messages = [{"role": "user", "content": "Remember the number 7"},
                    {"role": "assistant", "content": "OK"},
                    {"role": "user", "content": "Multiply it by 4"}]
        self.agent.ide_step({"messages": messages, "tools": []})
        self.assertEqual(self.model.complete.call_args.args[0], messages)


class SlowModel(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["messages"][-1]["content"] == "slow":
            self.server.waiting.set()
            self.connection.settimeout(4)
            if not self.connection.recv(1):
                self.server.released.set()
            return
        response = json.dumps({"choices": [{"message": {"role": "assistant", "content": "16"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


class CancellationTests(unittest.TestCase):
    def start_server(self, handler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        return server

    def test_disconnect_before_inference_skips_request(self):
        client, peer = socket.socketpair()
        self.addCleanup(client.close)
        peer.close()
        model = Qwen(api_key="test-key").for_client(client)
        with patch.object(model, "_connection") as connect:
            with self.assertRaises(ClientDisconnected):
                model.complete([], [])
            connect.assert_not_called()

    def test_closed_ide_cancels_stalled_model_and_other_window_stays_responsive(self):
        upstream = self.start_server(SlowModel)
        upstream.waiting = threading.Event()
        upstream.released = threading.Event()
        bridge = self.start_server(ContinueHandler)
        bridge.authorization = b"Bearer test"
        bridge.trace = Mock()
        bridge.debug_log = Mock()
        cancelled = threading.Event()
        def capture(event, **fields):
            if event == "cancelled":
                cancelled.set()
        bridge.debug_log.request.return_value = capture
        bridge.ide_mode = True
        bridge.model = Qwen(api_key="test", base_url=f"http://127.0.0.1:{upstream.server_port}/v1")

        def send(prompt):
            client = HTTPConnection(*bridge.server_address, timeout=2)
            self.addCleanup(client.close)
            body = {"model": AGENT_ID, "messages": [{"role": "user", "content": prompt}]}
            client.request("POST", "/v1/chat/completions", json.dumps(body),
                           {"Authorization": "Bearer test"})
            return client

        slow = send("slow")
        self.assertTrue(upstream.waiting.wait(2))
        answer = send("What is 4*4?").getresponse()
        self.assertEqual(json.load(answer)["choices"][0]["message"]["content"], "16")
        self.assertFalse(upstream.released.is_set())
        slow.close()
        self.assertTrue(upstream.released.wait(2))
        self.assertTrue(cancelled.wait(2))
        self.assertIsNone(bridge.model.client)
