from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from workspace import MAX_BYTES, Workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "project"
        self.root.mkdir()
        self.file = self.root / "Main.kt"
        self.file.write_bytes(b"// example\r\nfun twice(x: Int) = x + x\r\n")
        self.project = Workspace(self.root)

    def test_numbered_read_and_recursive_search(self):
        (self.root / "app").mkdir()
        (self.root / "app" / "Util.kt").write_text("val y = twice(4)")
        self.assertEqual(self.project.read_file("Main.kt", 2), "2: fun twice(x: Int) = x + x")
        self.assertEqual(len(self.project.search_text("twice").splitlines()), 2)
        self.assertEqual(self.project.search_text("twice", "app"),
                         f"{Path('app/Util.kt')}:1: val y = twice(4)")
        with self.assertRaises(ValueError):
            self.project.read_file("Main.kt", 0)

    def test_path_boundaries_and_credentials(self):
        outside = self.root.parent / "outside"
        outside.write_text("hidden-value")
        names = [".env", "api.key", "continue.yaml", "signing.jks", "local.properties"]
        for name in names:
            (self.root / name).write_text("hidden-value")
        for path in names + ["../outside", str(outside), str(self.file)]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.project.read_file(path)
        self.assertEqual(self.project.list_files(), "Main.kt")
        self.assertNotIn("hidden-value", self.project.search_text("hidden-value"))

    def test_links_cannot_be_used_to_read_or_edit(self):
        outside = self.root.parent / "outside"
        outside.write_text("private")
        (self.root / "link").symlink_to(self.root.parent, target_is_directory=True)
        (self.root / "linked.txt").hardlink_to(outside)
        approval = Mock(return_value=True)
        for path in ("link/outside", "linked.txt"):
            with self.assertRaises(ValueError):
                self.project.read_file(path)
            with self.assertRaises(ValueError):
                Workspace(self.root, approval).replace_text(path, "private", "changed")
        approval.assert_not_called()
        self.assertNotIn("private", self.project.search_text("private"))

    def test_key_file_with_a_custom_name_is_also_excluded(self):
        key = self.root / "credentials.txt"
        key.write_text("hidden-value")
        project = Workspace(self.root, private_files=[key])
        self.assertNotIn(key.name, project.list_files())
        self.assertNotIn("hidden-value", project.search_text("hidden-value"))
        with self.assertRaises(ValueError):
            project.read_file(key.name)

    def test_binary_and_oversized_files(self):
        for data in (b"x\x00y", b"\xff", b"x" * (MAX_BYTES + 1)):
            self.file.write_bytes(data)
            with self.assertRaises(ValueError):
                self.project.read_file("Main.kt")

    def test_edit_requires_approval_and_unique_match(self):
        original = self.file.read_bytes()
        self.assertNotIn(self.project.replace_text, self.project.tools())
        with self.assertRaises(ValueError):
            self.project.replace_text("Main.kt", "x + x", "2 * x")
        approval = Mock(return_value=False)
        editor = Workspace(self.root, approval)
        with self.assertRaises(ValueError):
            editor.replace_text("Main.kt", "x", "y")
        approval.assert_not_called()
        editor.replace_text("Main.kt", "x + x", "2 * x")
        self.assertIn("+fun twice(x: Int) = 2 * x", approval.call_args.args[0])
        self.assertEqual(self.file.read_bytes(), original)
        approval.return_value = True
        editor.replace_text("Main.kt", "x + x", "2 * x")
        self.assertEqual(self.file.read_bytes(), original.replace(b"x + x", b"2 * x"))

    def test_external_change_during_review_wins(self):
        def approve(diff):
            self.file.write_text("saved by IDE")
            return True

        with self.assertRaisesRegex(ValueError, "changed"):
            Workspace(self.root, approve).replace_text("Main.kt", "x + x", "2 * x")
        self.assertEqual(self.file.read_text(), "saved by IDE")
