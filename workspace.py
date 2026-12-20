"""Project tools. The caller chooses the root and supplies any editing approval UI."""

import difflib
import os
from pathlib import Path
import tempfile


SKIP = {
    "__pycache__", "node_modules", "build", "dist", "venv", "target",
    "api.key", "continue.yaml", "setup.log", "local.properties", "key.properties",
    "gradle.properties", "google-services.json",
}
PRIVATE_SUFFIXES = {".key", ".pem", ".keystore", ".jks", ".p12", ".pfx"}
MAX_BYTES = 512 * 1024


def allowed(name):
    return (not name.startswith(".") and name.lower() not in SKIP
            and Path(name).suffix.lower() not in PRIVATE_SUFFIXES)


class Workspace:
    def __init__(self, root, approve=None, *, private_files=()):
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError(f"Expected a project directory at {self.root}")
        self.approve = approve
        self.private_files = {Path(file).resolve() for file in private_files}

    def tools(self):
        tools = [self.list_files, self.read_file, self.search_text]
        if self.approve:
            tools.append(self.replace_text)
        return tools

    def _path(self, name):
        relative = Path(name)
        if relative.anchor or ".." in relative.parts or "\x00" in name:
            raise ValueError("Use a relative path inside the project")
        path = self.root
        for part in relative.parts:
            path = path / part
            if not allowed(part) or path.is_symlink():
                raise ValueError("Excluded path or symbolic link")
        resolved = path.resolve()
        if resolved in self.private_files:
            raise ValueError("Excluded private file")
        if not resolved.is_relative_to(self.root):
            raise ValueError("Path leaves the project")
        return path

    def _read(self, path):
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("Expected a regular file without links")
        with path.open("rb") as source:
            data = source.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES or b"\0" in data:
            raise ValueError("Binary file or larger than 512 KiB")
        return data.decode("utf-8")

    def list_files(self, path: str = ".") -> str:
        """List one project directory (default '.')."""
        entries = []
        for item in sorted(self._path(path).iterdir()):
            if allowed(item.name) and item not in self.private_files and not item.is_symlink():
                if item.is_dir() or item.is_file():
                    entries.append(item.name + ("/" if item.is_dir() else ""))
        return "\n".join(entries) or "(empty directory)"

    def read_file(self, path: str, start_line: int = 1) -> str:
        """Read 80 numbered lines. Relative path, default line 1."""
        if start_line < 1:
            raise ValueError("Line numbers start at 1")
        lines = self._read(self._path(path)).splitlines()
        chunk = lines[start_line - 1:start_line + 79]
        result = [f"{i}: {line}" for i, line in enumerate(chunk, start_line)]
        if start_line + len(chunk) <= len(lines):
            result.append(f"[continue at line {start_line + len(chunk)}]")
        return "\n".join(result) or "(end of file)"

    def search_text(self, query: str, path: str = ".") -> str:
        """Search recursively for literal text, case-sensitive."""
        folder = self._path(path)
        if not folder.is_dir() or not query:
            raise ValueError("Provide a directory and nonempty search text")
        hits = []
        remaining = 1000
        for directory, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if allowed(d) and not (Path(directory) / d).is_symlink())
            for name in sorted(files):
                if not allowed(name):
                    continue
                relative = (Path(directory) / name).relative_to(self.root)
                if remaining == 0:
                    return "\n".join(hits + ["[file limit reached, narrow the search path]"])
                remaining -= 1
                try:
                    text = self._read(self._path(relative.as_posix()))
                except (ValueError, OSError):
                    continue
                for number, line in enumerate(text.splitlines(), 1):
                    if query in line:
                        hits.append(f"{relative}:{number}: {line[:240]}")
                        if len(hits) == 25:
                            return "\n".join(hits + ["[match limit reached]"])
        return "\n".join(hits) or "(no matches in readable files)"

    def replace_text(self, path: str, old_text: str, new_text: str) -> str:
        """Replace one unique block without line numbers. Requires approval. Never retry declines."""
        if not self.approve:
            raise ValueError("Editing is disabled")
        target = self._path(path)
        original = self._read(target)
        if "\r\n" in original:
            old_text = old_text.replace("\r\n", "\n").replace("\n", "\r\n")
            new_text = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
        first = original.find(old_text)
        if not old_text or old_text == new_text or first < 0 or first != original.rfind(old_text):
            raise ValueError("Supply a unique existing block and different replacement text")
        updated = original.replace(old_text, new_text, 1)
        if "\x00" in updated or len(updated.encode()) > MAX_BYTES:
            raise ValueError("Invalid or oversized replacement")
        diff = difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
                                    fromfile=f"a/{path}", tofile=f"b/{path}")
        preview = "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                          for line in diff)
        if not self.approve(preview):
            return "User declined. File unchanged."
        if self._read(self._path(path)) != original:
            raise ValueError("File changed during review. Re-read before proposing another edit")
        out = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
        temporary = Path(out.name)
        try:
            with out:
                out.write(updated.encode())
            temporary.chmod(target.stat().st_mode & 0o777)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return f"Updated {path}."
