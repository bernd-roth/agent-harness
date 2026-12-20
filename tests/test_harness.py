import unittest
from unittest.mock import Mock

from harness import Agent


def call(name, arguments, identifier=None):
    return {"id": identifier, "type": "function",
            "function": {"name": name, "arguments": arguments}}


def double(number: int) -> str:
    """Double the number."""
    return str(number * 2)


class HarnessTests(unittest.TestCase):
    def test_multiple_calls_and_follow_up(self):
        model = Mock()
        model.complete.side_effect = [
            {"tool_calls": [call("double", '{"number":4}', "a"), call("double", {"number": 7})]},
            {"content": "8 and 14"}, {"content": "22"},
        ]
        agent = Agent(model, [double])
        self.assertEqual(agent.ask("Double 4 and 7"), "8 and 14")
        messages, schemas = model.complete.call_args.args
        self.assertEqual(schemas[0]["function"]["parameters"]["required"], ["number"])
        self.assertEqual([m["role"] for m in messages],
                         ["system", "user", "assistant", "tool", "tool"])
        self.assertEqual([(m["tool_call_id"], m["content"]) for m in messages[-2:]],
                         [("a", "8"), ("call_1", "14")])
        self.assertEqual(agent.ask("Add those results"), "22")
        self.assertEqual([m["role"] for m in model.complete.call_args.args[0]],
                         ["system", "user", "assistant", "user"])

    def test_invalid_requests_are_returned_as_tool_errors(self):
        model = Mock()
        model.complete.side_effect = [
            {"tool_calls": [call("run_shell", "{}"), call("double", "{"),
                            call("double", "[]"), call("double", {"number": True}),
                            call("double", {}), call("double", {"number": 5, "extra": 0})]},
            {"content": "I couldn't do it."},
        ]
        Agent(model, [double]).ask("test double")
        for result in model.complete.call_args.args[0][-6:]:
            self.assertTrue(result["content"].startswith("Tool error:"))

    def test_over_budget_batch_does_not_run_or_pollute_history(self):
        events = []

        def touch() -> str:
            events.append(True)
            return "OK"

        model = Mock()
        model.complete.return_value = {"tool_calls": [call("touch", "{}"), call("touch", "{}")]}
        agent = Agent(model, [touch], max_calls=1)
        with self.assertRaisesRegex(RuntimeError, "limit"):
            agent.ask("try")
        self.assertEqual(events, [])
        self.assertEqual(agent.history, [])

    def test_loop_is_bounded_even_if_the_model_repeats(self):
        model = Mock()
        model.complete.return_value = {"tool_calls": [call("double", {"number": 1})]}
        with self.assertRaisesRegex(RuntimeError, "limit"):
            Agent(model, [double], max_calls=2).ask("test double")
        self.assertEqual(model.complete.call_count, 3)

    def test_only_four_completed_turns_are_kept(self):
        model = Mock()
        model.complete.return_value = {"content": "ok"}
        agent = Agent(model)
        for i in range(6):
            agent.ask(str(i))
        self.assertEqual(len(agent.history), 8)
        self.assertEqual(agent.history[0]["content"], "2")
        self.assertEqual(model.complete.call_args.args[1], [])
