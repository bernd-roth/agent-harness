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
from debug_log import DebugLog
from qwen import MODEL, Qwen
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

    def test_upgrade_to_all_projects_and_restore(self):
        install(self.config, ORIGINAL, TOKEN)
        old = read_config(self.config)
        self.assertIn("contextLength: 32768", old)
        backup = install(self.config, old, TOKEN, "Qwen4-35B-A3B")
        self.assertEqual(backup.read_text(), old)
        new = read_config(self.config)
        self.assertIn("Python agent - Qwen4-35B-A3B", new)
        self.assertIn("contextLength: 32768", new)
        self.assertIn("basePlanSystemMessage", new)
        self.assertIn("baseAgentSystemMessage", new)
        self.assertEqual(original_and_token(new), (ORIGINAL, TOKEN))
        self.assertIsNone(install(self.config, new, TOKEN, "Qwen4-35B-A3B"))
        restore(self.config)
        self.assertEqual(read_config(self.config), ORIGINAL)

    def test_upgrade_context_once_for_each_profile_without_touching_other_models(self):
        source = ORIGINAL.replace("  - name: Other", "  - name: Other\n    contextLength: 8192")
        for model, newline in ((None, "\n"), ("Qwen4-35B-A3B", "\r\n")):
            with self.subTest(model=model):
                original = source.replace("\n", newline)
                self.config.write_bytes(original.encode())
                install(self.config, original, TOKEN, model)
                expected = read_config(self.config)
                self.assertEqual(expected.count("contextLength: 32768"), 1)
                previous = expected.replace("contextLength: 32768", "contextLength: 8192")
                self.config.write_bytes(previous.encode())
                self.assertEqual(original_and_token(previous), (original, TOKEN))
                backup = install(self.config, previous, TOKEN, model)
                self.assertEqual(backup.read_bytes(), previous.encode())
                self.assertEqual(read_config(self.config), expected)
                self.assertIsNone(install(self.config, expected, TOKEN, model))
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    original_and_token(previous.replace("127.0.0.1:8765", "other:8765"))
                restore(self.config)
                self.assertEqual(read_config(self.config), original)

    def test_model_and_workspace_switches_always_use_32k(self):
        current = ORIGINAL
        for model in ("Qwen4-35B-A3B", "Qwen3-Coder-Next", None, "Qwen4-35B-A3B"):
            install(self.config, current, TOKEN, model)
            current = read_config(self.config)
            self.assertEqual(current.count("contextLength: 32768"), 1)
            self.assertEqual(original_and_token(current), (ORIGINAL, TOKEN))

    def test_only_agent_restarts_with_private_key_and_restores_empty_list(self):
        key_file = self.root / "upstream.key"
        key_file.write_text(KEY + "\n")
        args = Namespace(workspace=None, key_file=key_file, edit=False, restore_continue=False,
                         model="Qwen4-35B-A3B")
        source = "name: Local Config\r\nmodels: [] # local\r\n# Keep\r\nrules:\r\n  - Be concise\r\n"
        self.config.write_bytes(source.encode())
        with (patch("continue_bridge.Path.home", return_value=self.root),
              patch("continue_bridge.ThreadingHTTPServer") as constructor,
              patch("continue_bridge.find_upstream_key", side_effect=AssertionError),
              patch("sys.stdout", new_callable=io.StringIO) as stdout):
            run_bridge(args, Mock(), None)
            installed = read_config(self.config)
            self.assertEqual(installed.count("- name:"), 1)
            self.assertNotIn(KEY, installed)
            self.assertEqual(original_and_token(installed)[0], source)
            run_bridge(args, Mock(), None)
            self.assertEqual(read_config(self.config), installed)
            server = constructor.return_value.__enter__.return_value
            self.assertEqual(server.model.key, KEY)
            self.assertNotIn(KEY, stdout.getvalue())
            self.assertEqual(len(list(self.config.parent.rglob("*.bak"))), 1)
            args.restore_continue = True
            run_bridge(args, Mock(), None)
            self.assertEqual(read_config(self.config), source)

    def test_only_agent_missing_key_preserves_configuration(self):
        source = "name: Local Config\nmodels: []\n"
        self.config.write_text(source)
        install(self.config, source, TOKEN, "Qwen4-35B-A3B")
        installed = read_config(self.config)
        args = Namespace(workspace=None, key_file=None, edit=False, restore_continue=False,
                         model="Qwen4-35B-A3B")
        with (patch("continue_bridge.Path.home", return_value=self.root),
              self.assertRaisesRegex(ValueError, "Supply --key-file")):
            run_bridge(args, Mock(), None)
        self.assertEqual(read_config(self.config), installed)

    def test_global_bridge_never_constructs_a_local_workspace(self):
        args = Namespace(workspace=None, key_file=None, edit=False, restore_continue=False,
                         model="Qwen4-35B-A3B")
        self.config.write_text(ORIGINAL.replace(MODEL, args.model))
        with (patch("continue_bridge.Path.home", return_value=self.root),
              patch("continue_bridge.ThreadingHTTPServer") as constructor,
              patch("continue_bridge.Workspace") as workspace, patch("sys.stdout", io.StringIO())):
            run_bridge(args, Mock(), None)
            workspace.assert_not_called()
            server = constructor.return_value.__enter__.return_value
            self.assertTrue(server.ide_mode)
            self.assertEqual(server.model.model, args.model)
            self.assertEqual(server.model.key, KEY)
            self.assertEqual(server.tools, [])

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
        self.log_path = root / "logs" / "debug.jsonl"
        (root / "Example.kt").write_text("val number = 42")
        self.server = Namespace(authorization=f"Bearer {TOKEN}".encode(),
                                model=Mock(), tools=Workspace(root).tools(), trace=None)
        self.data = {"model": AGENT_ID, "messages": [
            {"role": "system", "content": "IDE prompt"},
            {"role": "user", "content": [{"type": "text", "text": "Read Example.kt"}]},
        ]}

    def send(self, key=TOKEN, endpoint="/v1/chat/completions"):
        body = json.dumps(self.data).encode()
        request = (f"POST {endpoint} HTTP/1.1\r\nAuthorization: Bearer {key}\r\n"
                   f"Content-Length: {len(body)}\r\n\r\n").encode() + body
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(request)
        output = io.BytesIO()
        sock.sendall.side_effect = output.write
        ContinueHandler(sock, ("127.0.0.1", 1), self.server)
        return output.getvalue().split(b"\r\n\r\n", 1)

    def debug_events(self):
        return [json.loads(line) for line in self.log_path.read_text().splitlines()]

    def test_debug_compares_original_request_with_actual_qwen_body_and_answer(self):
        self.server.ide_mode = True
        self.server.debug_log = DebugLog(self.log_path, (TOKEN, KEY), None)
        self.server.model = Qwen(api_key=KEY)
        self.data.update(stream=True, max_tokens=50, tools=[
            {"type": "function", "function": {"name": "read_file"}}])
        self.data["messages"] += [{"role": "assistant", "content": "Previous answer"},
                                  {"role": "user", "content": "What is 4*4?"}]
        upstream = Mock()
        reply = upstream.getresponse.return_value
        reply.status = 200
        reply.read.return_value = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "16"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 43, "completion_tokens": 1}
        }).encode()
        with patch.object(Qwen, "_connection", return_value=upstream), patch("qwen.disconnected", return_value=False):
            headers, body = self.send()
        self.assertIn(b"200 OK", headers)
        self.assertIn(b"16", body)
        events = self.debug_events()
        self.assertEqual(len({e["request_id"] for e in events}), 1)
        self.assertEqual([e["event"] for e in events], [
            "continue_request", "routing", "qwen_request", "qwen_result", "continue_response"])
        self.assertEqual(events[0]["body"], self.data)
        self.assertEqual(events[1]["selected_tools"], [])
        self.assertEqual(events[1]["available_tools"], ["read_file"])
        self.assertEqual(events[1]["messages_removed"], 2)
        self.assertEqual(events[2]["body"], json.loads(upstream.request.call_args.args[2]))
        self.assertEqual(events[2]["request_id"], upstream.request.call_args.args[3]["X-Request-ID"])
        self.assertEqual(events[3]["usage"]["prompt_tokens"], 43)
        self.assertEqual(events[4]["message"]["content"], "16")
        self.assertNotIn("Authorization", self.log_path.read_text())
        self.assertIsNone(self.server.model.debug)

    def test_debug_skips_unauthenticated_requests_and_records_errors_and_direct_reads(self):
        self.server.ide_mode = True
        self.server.debug_log = DebugLog(self.log_path, (TOKEN, KEY), None)
        self.assertIn(b"401", self.send(KEY)[0])
        self.assertFalse(self.log_path.exists())
        self.data["tools"] = [{"type": "function", "function": {
            "name": "read_file", "parameters": {"properties": {"filepath": {}}}}}]
        self.send()
        events = self.debug_events()
        self.assertEqual([e["event"] for e in events], ["continue_request", "routing", "continue_response"])
        self.assertEqual(events[1]["action"], "direct_read")
        self.assertEqual(events[2]["message"]["tool_calls"][0]["function"]["name"], "read_file")
        self.data["messages"] = []
        self.assertIn(b"400", self.send()[0])
        self.assertEqual(self.debug_events()[-1]["status"], 400)
        self.assertNotEqual(events[0]["request_id"], self.debug_events()[-1]["request_id"])

    def test_debug_captures_edit_before_normalization_and_survives_disk_failure(self):
        self.server.ide_mode = True
        self.server.model.complete.return_value = {"content": "Updated"}
        self.data = {"model": AGENT_ID, "prompt": "Edit this text."}
        trace = Mock()
        self.server.debug_log = DebugLog(self.log_path, (TOKEN, KEY), trace)
        self.send(endpoint="/v1/completions")
        self.assertEqual(self.debug_events()[0]["body"], self.data)
        with patch.object(DebugLog, "_append", side_effect=OSError("cannot write")):
            self.assertIn(b"Updated", self.send(endpoint="/v1/completions")[1])
        trace.assert_called_once()
        self.assertNotIn("Edit this text", str(trace.call_args))

    def test_project_independent_read_sse_and_context_isolation(self):
        self.server.ide_mode = True
        self.data["messages"][0]["content"] = "Plan mode. Inspect only."
        self.data["tools"] = [{"type": "function", "function": {
            "name": "read_file", "parameters": {"properties": {"filepath": {"type": "string"}}}}}]
        initial = self.data["messages"]
        for value in ("project one", "project two"):
            self.data["stream"] = True
            self.data["messages"] = initial
            before = self.server.model.complete.call_count
            headers, body = self.send()
            self.assertIn(b"text/event-stream", headers)
            self.assertEqual(self.server.model.complete.call_count, before)
            chunks = [json.loads(l[6:])["choices"][0] for l in body.splitlines() if l.startswith(b"data: {")]
            self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
            call, = chunks[1]["delta"]["tool_calls"]
            self.assertEqual(call.pop("index"), 0)
            self.assertEqual(json.loads(call["function"]["arguments"]), {"filepath": "Example.kt"})
            self.data["messages"] = initial + [
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "content": value, "tool_call_id": call["id"]}]
            self.server.model.complete.return_value = {"content": "OK"}
            self.assertIn(b"200 OK", self.send()[0])
            messages, schemas = self.server.model.complete.call_args.args
            self.assertEqual(schemas, [])
            self.assertEqual(len(messages), 4)
            self.assertEqual(messages[-1]["content"], value)
            self.assertNotIn("val number = 42", str(messages))

    def test_plan_blocks_write_even_if_offered_but_agent_can_request_approval(self):
        self.server.ide_mode = True
        self.data["messages"][1]["content"] = "Edit Example.kt"
        self.data["tools"] = [{"type": "function", "function": {"name": "edit_existing_file"}}]
        self.server.model.complete.return_value = {"content": "", "tool_calls": [
            {"id": "edit1", "function": {"name": "edit_existing_file", "arguments": "{}"}}]}
        self.data["messages"][0]["content"] = "Plan mode. Inspect only."
        self.assertIn(b"502", self.send()[0])
        self.assertEqual(self.server.model.complete.call_args.args[1], [])
        self.data["messages"][0]["content"] = "Agent mode. Verify changes."
        headers, body = self.send()
        self.assertIn(b"200 OK", headers)
        self.assertEqual(json.loads(body)["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(self.server.model.complete.call_args.args[1], self.data["tools"])

    def test_ide_chat_and_edit_prompts_preserve_context(self):
        self.server.ide_mode = True
        self.server.model.complete.return_value = {"content": "OK"}
        self.assertIn(b"200 OK", self.send()[0])
        messages, tools = self.server.model.complete.call_args.args
        self.assertEqual(messages[0]["content"], "IDE prompt")
        self.assertEqual(tools, [])
        self.data = {"model": AGENT_ID, "prompt": "Apply the proposed diff."}
        headers, body = self.send(endpoint="/v1/completions")
        self.assertIn(b"200 OK", headers)
        self.assertEqual(json.loads(body)["choices"][0]["text"], "OK")
        self.assertEqual(self.server.model.complete.call_args.args[0][-1]["content"], self.data["prompt"])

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
