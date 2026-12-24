"""Verify that debug output is private, bounded and safe to read concurrently."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from debug_log import DebugLog


class LogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "private" / "debug.jsonl"
        self.trace = Mock()
        self.log = DebugLog(self.path, ("local-example", "remote-example"), self.trace)

    def test_masks_configured_keys_and_common_credentials_without_mutating_prompts(self):
        data = {"messages": [{"content": "local-example\nQWEN4_API_KEY=third-example\n"
                             "Authorization: Bearer fourth-example\n"
                             "password='foo bar'\nÜnicode"}],
                "apiKey": "fifth-example", "meta": [{"access_token": "sixth-example"}],
                "arguments": '{"password":"seventh-example"}',
                "other": "remote-example", "max_tokens": 88}
        original = json.dumps(data)
        self.log.request()("continue_request", body=data)
        self.assertEqual(original, json.dumps(data))
        raw = self.path.read_text(encoding="utf-8")
        self.assertEqual(len(raw.splitlines()), 1)
        self.assertNotIn("-example", raw)
        self.assertNotIn("foo bar", raw)
        self.assertIn("Ünicode", raw)
        self.assertEqual(json.loads(raw)["body"]["max_tokens"], 88)
        self.trace.assert_not_called()

    def test_rotation_retains_only_recent_complete_records_with_private_modes(self):
        log = DebugLog(self.path, (), self.trace, max_bytes=100, backups=2)
        for i in range(6):
            log.request()("test", number=i, text="x" * 100)
        files = sorted(self.path.parent.iterdir())
        self.assertEqual([json.loads(f.read_text())["number"] for f in files], [5, 4, 3])
        if os.name == "posix":
            self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700)
            for f in files:
                self.assertEqual(f.stat().st_mode & 0o777, 0o600)

    def test_concurrent_requests_stay_separate(self):
        def write(i):
            log = self.log.request()
            log("start", i=i)
            log("finish", i=i)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(write, range(40)))
        requests = {}
        for line in self.path.read_text().splitlines():
            event = json.loads(line)
            requests.setdefault(event["request_id"], []).append(event)
        self.assertEqual(len(requests), 40)
        for start, finish in requests.values():
            self.assertEqual(start["i"], finish["i"])
            self.assertLessEqual(start["elapsed_ms"], finish["elapsed_ms"])

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_rejects_symlink_and_insecure_directory(self):
        target = self.path.parent.parent / "unrelated"
        target.write_text("unchanged")
        self.path.parent.mkdir(mode=0o700)
        self.path.symlink_to(target)
        self.log.request()("test", payload="sensitive data")
        self.assertEqual(target.read_text(), "unchanged")
        self.path.unlink()
        self.path.parent.chmod(0o755)
        self.log.request()("test", payload="sensitive data")
        self.assertFalse(self.path.exists())
        self.trace.assert_called_once()
        self.assertNotIn("sensitive data", str(self.trace.call_args))
