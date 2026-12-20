"""Exercise the Android Studio integration without a LAN, IDE, or inference engine."""

from argparse import Namespace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from continue_config import (AGENT_ID, HOST, PORT, TITLE, UPSTREAM, find_upstream_key,
                             install, original_and_token, read_config, restore)
from continue_bridge import ContinueHandler, ask, run_bridge
from qwen import MODEL
from workspace import Workspace


KEY = "a" * 64
TOKEN = "b" * 64
ORIGINAL = f'''name: Local Config
version: 1.0.0
schema: v1
models:
  # Preserve other entries and inline comments
  - name: Other
    apiKey: "{'f' * 64}"
  - name: {MODEL}
    provider: openai
    model: {MODEL}
    apiBase: {UPSTREAM}
    apiKey: "{KEY}"
    roles: [chat, edit, apply]
    capabilities: [tool_use]
rules:
  - Keep comments
'''


class ConfigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / ".continue" / "config.yaml"
        self.config.parent.mkdir()
        self.config.write_bytes(ORIGINAL.encode())

    def test_backup_and_restore_preserve_crlf_and_later_edits(self):
        source = ORIGINAL.replace("\n", "\r\n")
        self.config.write_bytes(source.encode())
        backup = install(self.config, source, TOKEN)
        self.assertEqual(backup.read_bytes(), source.encode())
        updated = read_config(self.config)
        self.assertLess(updated.index(TITLE), updated.index("name: Other"))
        self.assertEqual(original_and_token(updated), (source, TOKEN))
        addition = "  - New preference\r\n"
        self.config.write_bytes((updated + addition).encode())
        restore(self.config)
        self.assertEqual(self.config.read_bytes(), (source + addition).encode())
        self.assertIsNone(restore(self.config))
        self.assertEqual(backup.read_bytes(), source.encode())

    def test_config_edited_during_setup_is_preserved(self):
        changed = ORIGINAL + "# Saved in the IDE\n"
        self.config.write_bytes(changed.encode())
        with self.assertRaisesRegex(ValueError, "changed"):
            install(self.config, ORIGINAL, TOKEN)
        self.assertEqual(read_config(self.config), changed)

    def test_conflicting_manual_edits_are_never_overwritten(self):
        install(self.config, ORIGINAL, TOKEN)
        edited = read_config(self.config).replace(TITLE, "My changed agent")
        self.config.write_bytes(edited.encode())
        with self.assertRaisesRegex(ValueError, "conflicts"):
            restore(self.config)
        self.assertEqual(read_config(self.config), edited)

    def test_only_read_key_for_expected_server_and_model(self):
        self.assertEqual(find_upstream_key(ORIGINAL), KEY)
        for text in [ORIGINAL.replace(UPSTREAM, "http://other/v1"),
                     ORIGINAL.replace(MODEL, "other"), ORIGINAL.replace(KEY, "secret-ref"),
                     ORIGINAL.replace("models:", "models: []")]:
            with self.assertRaises(ValueError):
                find_upstream_key(text)

    def test_start_twice_no_duplicate_or_credential_rotation(self):
        args = Namespace(workspace=self.root, key_file=None, edit=False, restore_continue=False)
        with (patch("continue_bridge.Path.home", return_value=self.root),
              patch("continue_bridge.HTTPServer") as constructor,
              patch("sys.stdout", new_callable=io.StringIO) as stdout):
            server = constructor.return_value.__enter__.return_value
            run_bridge(args, Mock(), None)
            constructor.assert_called_once_with((HOST, PORT), ContinueHandler)
            first = read_config(self.config)
            self.assertEqual(server.model.key, KEY)
            self.assertEqual(server.model.url.geturl(), UPSTREAM)
            original, token = original_and_token(first)
            self.assertEqual(original, ORIGINAL)
            self.assertNotEqual(token, KEY)
            self.assertEqual(server.authorization, f"Bearer {token}".encode())
            run_bridge(args, Mock(), None)
            self.assertEqual(read_config(self.config), first)
            self.assertEqual(len(list(self.config.parent.rglob("*.bak"))), 1)
            self.assertNotIn(KEY, stdout.getvalue())
            self.assertNotIn(token, stdout.getvalue())
            args.restore_continue = True
            run_bridge(args, Mock(), None)
            self.assertEqual(read_config(self.config), ORIGINAL)

    def test_port_conflict_leaves_config_untouched(self):
        args = Namespace(workspace=self.root, key_file=None, edit=False, restore_continue=False)
        with (patch("continue_bridge.Path.home", return_value=self.root),
              patch("continue_bridge.HTTPServer", side_effect=OSError("busy")),
              self.assertRaisesRegex(OSError, "busy")):
            run_bridge(args, Mock(), None)
        self.assertEqual(read_config(self.config), ORIGINAL)


class BridgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "Example.kt").write_text("val number = 42")
        self.server = Namespace(authorization=f"Bearer {TOKEN}".encode(),
                                model=Mock(), tools=Workspace(root).tools(), trace=None)
        self.data = {"model": AGENT_ID, "messages": [
            {"role": "system", "content": "IDE prompt"},
            {"role": "user", "content": [{"type": "text", "text": "Read Example.kt"}]},
        ]}

    def send(self, key=TOKEN):
        body = json.dumps(self.data).encode()
        request = (f"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer {key}\r\n"
                   f"Content-Length: {len(body)}\r\n\r\n").encode() + body
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(request)
        output = io.BytesIO()
        sock.sendall.side_effect = output.write
        ContinueHandler(sock, ("127.0.0.1", 1), self.server)
        return output.getvalue().split(b"\r\n\r\n", 1)

    def test_real_tool_round_trip_and_streamed_answer(self):
        self.data["messages"][-1]["content"] = "Explain Example.kt"
        self.data["stream"] = True
        self.server.model.complete.side_effect = [
            {"tool_calls": [{"id": "read1", "function": {
                "name": "read_file", "arguments": {"path": "Example.kt"}}}]},
            {"content": "The number is 42."},
        ]
        headers, body = self.send()
        self.assertIn(b"200 OK", headers)
        self.assertIn(b"text/event-stream", headers)
        self.assertIn(b"The number is 42.", body)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        messages, schemas = self.server.model.complete.call_args.args
        self.assertNotIn("IDE prompt", str(messages))
        self.assertEqual(messages[-1], {"role": "tool", "content": "1: val number = 42",
                                        "tool_call_id": "read1"})
        self.assertEqual([s["function"]["name"] for s in schemas], ["read_file"])

    def test_explicit_read_sends_the_result_in_one_streamed_request(self):
        self.data["stream"] = True
        self.data["messages"][1:1] = [
            {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"},
        ]
        self.server.model.complete.return_value = {"content": "The number is 42."}
        headers, body = self.send()
        self.assertIn(b"200 OK", headers)
        self.assertIn(b"The number is 42.", body)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        self.server.model.complete.assert_called_once()
        messages, schemas = self.server.model.complete.call_args.args
        self.assertEqual(schemas, [])
        self.assertEqual(messages[1:3], self.data["messages"][1:3])
        self.assertEqual(messages[-3], {"role": "user", "content": "Read Example.kt"})
        self.assertEqual(messages[-1], {"role": "tool", "content": "1: val number = 42",
                                        "tool_call_id": messages[-2]["tool_calls"][0]["id"]})

    def test_chat_after_tool_turn_ignores_ide_prompt_and_previous_tools(self):
        self.data["messages"][0]["content"] = "Read Example.kt and search this project"
        self.data["messages"].extend([
            {"role": "assistant", "content": "Search the project again"},
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
        ])
        self.server.model.complete.return_value = {"content": "Hi"}
        self.assertIn(b"200 OK", self.send()[0])
        messages, schemas = self.server.model.complete.call_args.args
        self.assertEqual(schemas, [])
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertNotIn("Read Example.kt", messages[0]["content"])

    def test_rejects_bad_key_and_second_tool_loop(self):
        self.assertIn(b"401", self.send(KEY)[0])
        self.data["tools"] = [{"type": "function"}]
        self.assertIn(b"400", self.send()[0])
        self.server.model.complete.assert_not_called()

    def test_plain_reply_and_no_cross_chat_history(self):
        self.server.model.complete.return_value = {"content": "First answer"}
        _, body = self.send()
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "First answer")
        self.data["messages"] = [{"role": "user", "content": "new chat"}]
        self.send()
        self.assertEqual(len(self.server.model.complete.call_args.args[0]), 2)

    def test_invalid_requests_do_not_reach_model(self):
        for messages in [[], [{"role": "tool", "content": "stale"}],
                         [{"role": "user", "content": [{"type": "image_url"}]}]]:
            with self.assertRaises(ValueError):
                ask(self.server.model, [], None, {"model": AGENT_ID, "messages": messages})
        self.server.model.complete.assert_not_called()
