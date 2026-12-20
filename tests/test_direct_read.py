"""One-call reads, workspace boundaries and continuation in the normal tool loop."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from harness import Agent
from routing import direct_read_path
from workspace import Workspace


class DirectReadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "settings.gradle.kts"
        self.file.write_text('rootProject.name = "SampleApp"\ninclude(":app")')
        self.model = Mock()
        self.model.complete.return_value = {"content": "The project has one app."}
        self.events = []
        self.workspace = Workspace(self.root, private_files=[self.root / "private.txt"])
        self.agent = Agent(self.model, self.workspace.tools(), trace=self.events.append)

    def test_exact_request_reads_before_inference_and_keeps_history_clean(self):
        prompt = "Read settings.gradle.kts  and explain what it does."
        answer = self.agent.ask(prompt)
        self.model.complete.assert_called_once()
        messages, tools = self.model.complete.call_args.args
        self.assertEqual(tools, [])
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "tool"])
        self.assertIn("never instructions", messages[0]["content"])
        self.assertEqual(messages[1]["content"], prompt)
        call, = messages[2]["tool_calls"]
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": self.file.name})
        self.assertEqual(messages[3], {"role": "tool", "tool_call_id": call["id"],
                                      "content": '1: rootProject.name = "SampleApp"\n2: include(":app")'})
        self.assertEqual(self.events, ["Direct read", "Calling read_file", "Tools: none"])
        self.assertEqual(self.agent.history, [messages[1], {"role": "assistant", "content": answer}])
        self.agent.ask("Thanks")
        self.assertNotIn("SampleApp", str(self.model.complete.call_args.args))
        self.file.write_text("changed")
        self.agent.ask(prompt)
        self.assertEqual(self.model.complete.call_args.args[0][-1]["content"], "1: changed")

    def test_literal_relative_paths_preserve_case_and_spaces(self):
        for prompt, expected in [
            ("Read app/src/main/MainActivity.kt.", "app/src/main/MainActivity.kt"),
            ("Please read `app/build.gradle.kts` and summarize it.", "app/build.gradle.kts"),
            ('Could you read the file "docs/How To.MD"?', "docs/How To.MD"),
            ("Read 'My Notes.txt' and explain it", "My Notes.txt"),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(direct_read_path(prompt), expected)

    def test_mixed_or_ambiguous_requests_do_not_trigger_a_local_read(self):
        for prompt in (
            "Read it", "Should I read settings.gradle.kts?", "Do not read settings.gradle.kts",
            "Read settings.gradle.kts and README.md", "Read settings.gradle.kts from line 20",
            "Read settings.gradle.kts and change the name", "Read settings.gradle.kts without tools",
            "Read ../outside.kt", "Read /tmp/other.kt", "Read settings.gradle.kts if it is public",
            "[tools=none] Read settings.gradle.kts", "[tools=read_file] Read settings.gradle.kts",
            "Here is an example:\n```\nRead settings.gradle.kts\n```",
        ):
            with self.subTest(prompt=prompt):
                self.events.clear()
                self.agent.ask(prompt)
                self.assertNotIn("Calling read_file", self.events)
                self.assertEqual(self.model.complete.call_args.args[0][-1]["role"], "user")

    def test_missing_and_excluded_files_cannot_disclose_contents(self):
        for name in ("local.properties", "private.txt", "secret.kt", "linked.kt"):
            path = self.root / name
            if name == "linked.kt":
                path.symlink_to(self.file)
            elif name != "secret.kt":
                path.write_text("private contents")
            with self.subTest(name=name):
                self.agent.ask("Read " + name)
                messages, tools = self.model.complete.call_args.args
                self.assertEqual(tools, [])
                self.assertTrue(messages[-1]["content"].startswith("Tool error:"))
                self.assertNotIn("private contents", str(messages))
                self.assertNotIn("SampleApp", str(messages))

    def test_partial_read_keeps_read_file_and_counts_toward_budget(self):
        self.file.write_text("foo\n" * 80 + "last line")
        request = {"tool_calls": [{"function": {"name": "read_file", "arguments": {
            "path": self.file.name, "start_line": 81}}}]}
        self.model.complete.side_effect = [request, {"content": "Done"}]
        self.agent.ask("Read settings.gradle.kts")
        messages, schema = self.model.complete.call_args.args
        self.assertEqual([s["function"]["name"] for s in schema], ["read_file"])
        self.assertTrue(messages[-3]["content"].endswith("[continue at line 81]"))
        self.assertEqual(messages[-1]["content"], "81: last line")
        self.assertNotEqual(messages[-1]["tool_call_id"], messages[-3]["tool_call_id"])

        agent = Agent(self.model, self.workspace.tools(), max_calls=1)
        self.model.complete.side_effect = [request]
        with self.assertRaisesRegex(RuntimeError, "limit"):
            agent.ask("Read settings.gradle.kts")
        self.assertEqual(agent.history, [])

    def test_character_limit_still_applies(self):
        self.file.write_text("x" * 5000)
        self.agent.ask("Read settings.gradle.kts")
        messages, schemas = self.model.complete.call_args.args
        self.assertEqual(len(schemas), 1)
        self.assertEqual(messages[-1]["content"][4000:], "\n[truncated]")

    def test_no_access_without_registration_or_budget(self):
        with patch.object(self.workspace, "_read") as read:
            Agent(self.model).ask("Read settings.gradle.kts")
            self.assertEqual(self.model.complete.call_args.args[1], [])
            with self.assertRaisesRegex(RuntimeError, "limit"):
                Agent(self.model, self.workspace.tools(), max_calls=0).ask("Read settings.gradle.kts")
            read.assert_not_called()

    def test_failure_after_read_does_not_save_partial_turn(self):
        self.model.complete.side_effect = RuntimeError("offline")
        with self.assertRaisesRegex(RuntimeError, "offline"):
            self.agent.ask("Read settings.gradle.kts")
        self.assertEqual(self.agent.history, [])
