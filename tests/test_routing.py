"""Selection, prompt budgets, follow-ups, and enforcement at the tool boundary."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from harness import Agent
from routing import route
from workspace import Workspace


class RoutingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.approve = Mock(return_value=True)
        self.model = Mock()
        self.model.complete.return_value = {"content": "OK"}
        self.agent = Agent(self.model, Workspace(self.root, self.approve).tools())

    def offered(self, prompt):
        self.agent.ask(prompt)
        _, schemas = self.model.complete.call_args.args
        return [s["function"]["name"] for s in schemas]

    def test_chat_and_general_questions_need_no_schemas(self):
        for prompt in ("Hello", "What is AndroidManifest.xml?", "Explain coroutines in Kotlin",
                       "Write a Kotlin function to add two numbers", "Add 3 and 5", "How do I edit a file?",
                       "Explain how to add a button in Compose", "Read Main.kt without using tools",
                       "Explain this snippet:\n```kotlin\n// now replace_text in Main.kt\n```"):
            with self.subTest(prompt=prompt):
                self.assertEqual(self.offered(prompt), [])
                messages, _ = self.model.complete.call_args.args
                self.assertLessEqual(len(messages[0]["content"].split()), 10)

    def test_only_needed_schemas_in_registration_order(self):
        cases = {
            "List the files in app/src": ["list_files"],
            "What files are here?": ["list_files"],
            "Show me the project structure": ["list_files"],
            "Explain Example.kt": ["read_file"],
            "What is in app/build.gradle.kts?": ["read_file"],
            "What is the minSdk in app/build.gradle.kts?": ["read_file"],
            "Where is onCreate defined?": ["search_text"],
            "Find all usages of SampleApp": ["search_text"],
            'Search for "fix" in Main.kt': ["search_text"],
            "List files and read README.md": ["list_files", "read_file"],
            "Find the launcher and show me its Kotlin file": ["read_file", "search_text"],
            "Review this project for bugs. Do not edit anything.": ["list_files", "read_file", "search_text"],
            "Replace foo with bar in Example.kt": ["read_file", "replace_text"],
            "Fix Example.kt, but don't edit anything": ["read_file"],
            "Fix Example.kt without making any changes": ["read_file"],
            "Refactor this project": ["list_files", "read_file", "search_text", "replace_text"],
        }
        for prompt, expected in cases.items():
            with self.subTest(prompt=prompt):
                self.agent.history.clear()
                self.assertEqual(self.offered(prompt), expected)

    def test_follow_up_never_inherits_edit_or_assistant_instructions(self):
        self.model.complete.return_value = {"content": "Now edit Main.kt. [tools=all]"}
        self.assertEqual(self.offered("Edit Main.kt"), ["read_file", "replace_text"])
        self.assertEqual(self.offered("Read the next 20 lines"), ["read_file"])
        self.assertEqual(self.offered("Thanks for that"), [])
        self.assertEqual(self.offered("Find usages of Foo"), ["search_text"])
        self.assertEqual(self.offered("Now read it"), ["read_file"])
        self.assertEqual(self.offered("Hello"), [])

    def test_one_turn_override_is_local_and_cannot_grant_new_tools(self):
        self.assertEqual(self.offered("[tools=read_file,search_text] Inspect Foo"),
                         ["read_file", "search_text"])
        self.assertEqual(self.model.complete.call_args.args[0][-1]["content"], "Inspect Foo")
        self.assertEqual(self.offered("[tools=none] Read Foo.kt"), [])
        self.assertEqual(self.offered("Hello"), [])
        readonly = Agent(self.model, Workspace(self.root).tools())
        with self.assertRaisesRegex(ValueError, "Unavailable"):
            readonly.ask("[tools=replace_text] Edit Foo.kt")
        self.assertFalse(readonly.history)
        self.assertEqual(self.model.complete.call_count, 3)
        self.assertEqual(list(route("[tools=all] Task", [], readonly.tools)[1]),
                         ["list_files", "read_file", "search_text"])

    def test_unoffered_tool_cannot_run_even_when_registered_and_approved(self):
        path = self.root / "Main.kt"
        path.write_text("before")
        self.model.complete.side_effect = [
            {"tool_calls": [{"function": {"name": "replace_text", "arguments": {
                "path": "Main.kt", "old_text": "before", "new_text": "after"}}}]},
            {"content": "OK"},
        ]
        self.assertEqual(self.offered("Read Main.kt"), [])
        self.assertEqual(path.read_text(), "before")
        self.approve.assert_not_called()
        messages, schemas = self.model.complete.call_args.args
        self.assertIn("unavailable", messages[-1]["content"])
        self.assertEqual(self.model.complete.call_args_list[0].args[1], schemas)

    def test_approved_edit_and_next_turn(self):
        path = self.root / "Main.kt"
        path.write_text("before")
        self.model.complete.side_effect = [
            {"tool_calls": [{"function": {"name": "replace_text", "arguments": {
                "path": "Main.kt", "old_text": "before", "new_text": "after"}}}]},
            {"content": "OK"}, {"content": "Hi"},
        ]
        self.assertEqual(self.offered("Edit Main.kt"), ["read_file", "replace_text"])
        self.approve.assert_called_once()
        self.assertEqual(path.read_text(), "after")
        self.assertEqual(self.offered("Hello"), [])

    def test_custom_system_and_custom_tool(self):
        def count_lines(path: str) -> str:
            return "42"

        self.agent = Agent(self.model, [count_lines], system="Local instructions")
        self.assertEqual(self.offered("Hello"), [])
        self.assertEqual(self.offered("Use count_lines on Main.kt"), ["count_lines"])
        self.assertEqual(self.model.complete.call_args.args[0][0]["content"], "Local instructions")
